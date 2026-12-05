"""Screen an independent archived panel for usable, separated capture windows."""

import argparse
import csv
from pathlib import Path
import subprocess
from zipfile import ZipFile

import cv2
import numpy as np

from register_split_or_rescan_stage2 import (
    backproject, camera, local_fit, local_tracks, on_plane, plane_warp, pnp, project, sha, stats, transform, view, write,
)
from score_split_or_rescan_stage2 import ocr


ROOT = Path('results/split_or_rescan/stage4_booth_20261130/archive_screen')
WIDTH, HEIGHT = 480, 640
ANCHOR = 1864
PANEL = np.float32([[60, 34], [372, 24], [357, 456], [90, 466]])
TITLE = np.float32([[101, 280], [307, 273], [308, 298], [105, 305]])
BODY = np.float32([[106, 316], [242, 313], [243, 325], [107, 328]])
ANSWER = 'Ancient tombs of Sai Gon'
NATIVE_ROLE_CANDIDATES = {'fit_anchor': (ANCHOR, 1920, 1980), 'wide': (6180, 6240),
                          'targeted': (6660, 6720, 6780), 'score': (7680, 7800, 7860, 7980)}
EXPANDED_ROLE_CANDIDATES = {**NATIVE_ROLE_CANDIDATES, 'wide': tuple(range(6150, 6280, 15)),
                            'targeted': tuple(range(6660, 6841, 20))}


def to_native(points):
    upright = 3 * (np.asarray(points) + .5) - .5
    return np.column_stack((upright[:, 1], 1439 - upright[:, 0]))


def title_band(points, title, pad):
    return ((points >= title.min(axis=0) - pad) & (points <= title.max(axis=0) + pad)).all(axis=1)


def held_out_flow(anchor, polygon, title, body, image, k, initial, center, normal, anchor_pose, anchor_k, *, reserve_near=False,
                  near_pad=45, fit_band=None):
    start = np.maximum(0, np.floor(polygon.min(axis=0)).astype(int) - 24)
    end = np.minimum(anchor.shape[::-1], np.ceil(polygon.max(axis=0)).astype(int) + 24)
    x, y = start
    w, h = end - start
    source = anchor[y:y + h, x:x + w]
    valid = np.zeros_like(source)
    cv2.fillConvexPoly(valid, np.rint(polygon - start).astype(np.int32), 255)
    points = cv2.goodFeaturesToTrack(source, 1200, .008, 4., mask=valid, blockSize=5)[:, 0]
    if reserve_near:
        near_mask = np.zeros_like(valid)
        lower = np.ceil(title.min(axis=0) - start - near_pad).astype(int)
        upper = np.floor(title.max(axis=0) - start + near_pad).astype(int)
        cv2.rectangle(near_mask, tuple(lower), tuple(upper), 255, cv2.FILLED)
        extra = cv2.goodFeaturesToTrack(source, 240, .004, 5., mask=cv2.bitwise_and(valid, near_mask), blockSize=5)
        if extra is not None:
            outside = ~title_band(points + start, title, near_pad)
            points = np.concatenate((points[outside], extra[:, 0]))
    template = (source, (x, y, w, h), points, None, None)
    anchor_uv = points + start
    near = title_band(anchor_uv, title, near_pad)
    hold = near | title_band(anchor_uv, body, 32) | (np.floor(anchor_uv / 60).astype(int).sum(axis=1) % 3 == 0)
    corners = on_plane(polygon, anchor_pose, anchor_k, center, normal)
    world = on_plane(anchor_uv, anchor_pose, anchor_k, center, normal)
    hom = plane_warp(corners, anchor_pose, anchor_k, initial, k)
    observed, good, _, _ = local_tracks(image, hom, template)
    fit = good & ~hold
    check = good & near
    if fit.sum() < 16:
        return None
    warp, inliers = cv2.findHomography(anchor_uv[fit], observed[fit], cv2.RANSAC, 2.2)
    if warp is None or inliers.sum() < 14:
        return None
    adjusted, valid, _, _ = local_tracks(image, warp, template)
    fit = valid & ~hold & (np.linalg.norm(adjusted - transform(anchor_uv, warp), axis=1) <= 3.5)
    if fit_band is not None:
        local = fit & title_band(anchor_uv, title, fit_band)
        if local.sum() >= 35:
            fit = local
    if fit.sum() < 16:
        return None
    pose = local_fit(world[fit], adjusted[fit], k, initial)
    if fit_band is not None:
        fitted_warp = plane_warp(corners, anchor_pose, anchor_k, pose, k)
        observed, good, _, _ = local_tracks(image, fitted_warp, template)
        check = good & near
    return pose, stats((project(world, pose, k)[0] - observed)[check]), world[check], observed[check], int(fit.sum())


def metric_screen(out, use_flow, expanded):
    decoded = out / 'metric_pose_screen'
    results = out / 'metric_flow_expanded' if expanded else out / 'metric_flow_screen' if use_flow else decoded
    decoded.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    groups = EXPANDED_ROLE_CANDIDATES if expanded else NATIVE_ROLE_CANDIDATES
    frames = sorted({frame for group in groups.values() for frame in group})
    missing = [frame for frame in frames if not (decoded / f'{frame:06}.png').is_file()]
    select = '+'.join(f'eq(n\\,{frame})' for frame in missing)
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-threads', '4', '-ignore_editlist', '1', '-noautorotate',
               '-i', str(out / 'rgb.mp4'), '-vf', f'select={select}', '-fps_mode', 'passthrough',
               '-frames:v', str(len(missing)), '-pix_fmt', 'rgb24', '-compression_level', '3', str(decoded / 'rgb_%03d.png')]
    if missing:
        subprocess.run(command, check=True)
        for i, frame in enumerate(missing, 1):
            (decoded / f'rgb_{i:03}.png').replace(decoded / f'{frame:06}.png')
    csv_file = out.parent.parent / 'archive_revisit_20261130/fadddc42db/odometry.csv'
    with csv_file.open(encoding='utf-8-sig', newline='') as stream:
        poses = {int(row['frame']): {'intrinsics_native_px': {key: float(row[key]) for key in ('fx', 'fy', 'cx', 'cy')},
                                   'recorded_pose': {'position_m': [float(row[key]) for key in ('x', 'y', 'z')],
                                                     'quaternion_xyzw': [float(row[key]) for key in ('qx', 'qy', 'qz', 'qw')]}}
                 for row in csv.DictReader(stream, skipinitialspace=True) if int(row['frame']) in frames}
    archive = Path('mo.zip')
    native_pose = view(poses[ANCHOR])
    native_k = camera(poses[ANCHOR])
    polygon = to_native(PANEL)
    title = to_native(TITLE)
    literal_body = to_native(BODY)
    with ZipFile(archive) as source:
        files = [source.read(f'fadddc42db/{folder}/{ANCHOR:06}.png') for folder in ('depth', 'confidence')]
    depth, conf = [cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_UNCHANGED) for contents in files]
    coverage = np.zeros_like(conf, dtype=np.uint8)
    cv2.fillConvexPoly(coverage, np.rint(polygon / 7.5).astype(np.int32), 255)
    coverage = cv2.erode(coverage, np.ones((3, 3), np.uint8))
    yy, xx = np.where((coverage > 0) & (conf == 2) & (depth >= 300) & (depth <= 3000))
    anchors = backproject(np.column_stack((xx, yy)) * 7.5, depth[yy, xx] / 1000., native_pose, native_k)
    if len(anchors) < 100:
        raise ValueError(f'Only {len(anchors)} high-confidence depth points on the archive panel')
    for _ in range(3):
        center = anchors.mean(axis=0)
        normal = np.linalg.svd(anchors - center, full_matrices=False)[2][-1]
        residual = np.abs((anchors - center) @ normal)
        limit = max(.008, np.median(residual) * 3.5)
        anchors = anchors[residual <= limit]
    if len(anchors) < 100:
        raise ValueError('Too few inlier LiDAR points to anchor the panel')
    anchor_rgb = cv2.imread(str(decoded / f'{ANCHOR:06}.png'), cv2.IMREAD_GRAYSCALE)
    imgmask = np.zeros_like(anchor_rgb)
    cv2.fillConvexPoly(imgmask, np.rint(polygon).astype(np.int32), 255)
    template = cv2.SIFT_create(nfeatures=5000, contrastThreshold=.016)
    ref_keys, ref_desc = template.detectAndCompute(anchor_rgb, imgmask)
    ref_uv = np.asarray([key.pt for key in ref_keys])
    ref_world = on_plane(ref_uv, native_pose, native_k, center, normal)
    local = np.logical_and.reduce((ref_uv[:, 0] >= min(title[:, 0]) - 45, ref_uv[:, 0] <= max(title[:, 0]) + 45,
                                   ref_uv[:, 1] >= min(title[:, 1]) - 45, ref_uv[:, 1] <= max(title[:, 1]) + 45))
    extended = np.logical_and.reduce((ref_uv[:, 0] >= min(literal_body[:, 0]) - 20, ref_uv[:, 0] <= max(title[:, 0]) + 20,
                                      ref_uv[:, 1] >= min(title[:, 1]) - 20, ref_uv[:, 1] <= max(title[:, 1]) + 20))
    hold = local | extended | (np.arange(len(ref_uv)) % 5 == 0)
    title_world = on_plane(title, native_pose, native_k, center, normal)
    body_world = on_plane(literal_body, native_pose, native_k, center, normal)
    dst_title = np.float32([[0, 0], [619, 0], [619, 74], [0, 74]])
    dst_body = np.float32([[0, 0], [405, 0], [405, 38], [0, 38]])
    ref_crop = cv2.warpPerspective(anchor_rgb, cv2.getPerspectiveTransform(title.astype(np.float32), dst_title), (620, 75))
    binary = cv2.threshold(ref_crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    skeleton = (distance == cv2.dilate(distance, np.ones((3, 3), np.uint8))) & (distance > 0)
    ref_stroke = 2 * float(np.median(distance[skeleton]))
    ref_width = np.linalg.norm(title[1] - title[0])
    bf = cv2.BFMatcher()
    rows, cameras = [], {}
    for role, items in groups.items():
        for frame in items:
            path = decoded / f'{frame:06}.png'
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            k, odom = camera(poses[frame]), view(poses[frame])
            keys, desc = template.detectAndCompute(gray, None)
            matches = [a for a, b in bf.knnMatch(ref_desc, desc, k=2) if a.distance < .72 * b.distance]
            indices = np.array([match.queryIdx for match in matches], dtype=int)
            observed = np.asarray([keys[match.trainIdx].pt for match in matches])
            world = ref_world[indices]
            fit = ~hold[indices]
            solved, inliers = pnp(world[fit], observed[fit], k, radius=4.)
            if solved is None or len(inliers) < 24:
                rows.append({'role': role, 'frame': frame, 'match_count': len(matches), 'fit_inliers': len(inliers),
                             'near_title_checks': 0, 'recorded_near_title_median_px': '', 'refined_near_title_median_px': '',
                             'refined_near_title_p90_px': '', 'title_stroke_px': '', 'ocr_title': '', 'ocr_body_fragment': '',
                             'source_sha256': sha(path), 'status': 'insufficient pose inliers'})
                continue
            solved = local_fit(world[fit][inliers], observed[fit][inliers], k, solved)
            estimate, _ = project(world, solved, k)
            recorded, _ = project(world, odom, k)
            near = local[indices]
            signal = stats((estimate - observed)[near]) or {'count': 0, 'median': None, 'p90': None}
            recorded_signal = stats((recorded - observed)[near]) or {'median': None}
            fit_inliers = len(inliers)
            if use_flow:
                flow = held_out_flow(anchor_rgb, polygon, title, literal_body, gray, k, solved,
                                     center, normal, native_pose, native_k)
                if flow is not None:
                    solved, local_signal, check_world, check_uv, fit_inliers = flow
                    signal = local_signal or {'count': 0, 'median': None, 'p90': None}
                    recorded_signal = stats(project(check_world, odom, k)[0] - check_uv) or {'median': None}
                else:
                    signal = {'count': 0, 'median': None, 'p90': None}
            box, _ = project(title_world, solved, k)
            body_box, _ = project(body_world, solved, k)
            stroke = ref_stroke * np.linalg.norm(box[1] - box[0]) / ref_width
            title_crop = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(box.astype(np.float32), dst_title), (620, 75))
            body_crop = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(body_box.astype(np.float32), dst_body), (406, 39))
            cv2.imwrite(str(results / f'title_{frame:06}.png'), title_crop)
            cv2.imwrite(str(results / f'body_{frame:06}.png'), body_crop)
            title_ocr, body_ocr = ocr(title_crop), ocr(body_crop)
            status = 'candidate passes provisional title pose and source screen' if (
                signal['count'] >= 6 and signal['median'] <= .265625 * stroke and signal['p90'] <= .6 * stroke
                and title_ocr == ANSWER) else 'needs tighter pose or source qualification'
            rows.append({'role': role, 'frame': frame, 'match_count': len(matches), 'fit_inliers': fit_inliers,
                         'near_title_checks': signal['count'], 'recorded_near_title_median_px': recorded_signal['median'],
                         'refined_near_title_median_px': signal['median'], 'refined_near_title_p90_px': signal['p90'],
                         'title_stroke_px': float(stroke), 'ocr_title': title_ocr, 'ocr_body_fragment': body_ocr,
                         'source_sha256': sha(path), 'status': status})
            cameras[str(frame)] = {'pose': solved.tolist(), 'k_opencv': k.tolist(), 'title_checks': signal,
                                   'fit_inliers': fit_inliers, 'provisional_role': role}
    with (results / 'screen.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(results / 'metric_screen.json', {'frame_roles': groups, 'decode_command_for_missing_frames': command if missing else None,
                                          'fit_only_anchor_frame': ANCHOR, 'plane_center_world': center.tolist(),
                                          'plane_normal_world': normal.tolist(), 'depth_inliers': len(anchors),
                                          'plane_abs_median_mm': float(1000 * np.median(np.abs((anchors - center) @ normal))),
                                          'cameras': cameras, 'used_forward_backward_local_tracks': use_flow,
                                          'status': 'local archive candidate screen with one depth anchor; '
                                                                       'room fit, reference selection and capped fork remain pending'})
    print(f'Native archive pose screen: {len(cameras)} cameras, {sum(row["status"].startswith("candidate passes") for row in rows)} '
          'provisional title passes.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--metric', action='store_true')
    parser.add_argument('--flow', action='store_true', help='Use independent near-title optical-flow checks in the metric screen')
    parser.add_argument('--expanded', action='store_true', help='Screen more archived RGB frames near the matched route windows')
    args = parser.parse_args()
    out = args.output
    cv2.setNumThreads(2)
    if args.metric or args.flow or args.expanded:
        metric_screen(out, args.flow or args.expanded, args.expanded)
        return
    anchor_path = out / f'frame_{ANCHOR:06}.png'
    source = cv2.imread(str(anchor_path), cv2.IMREAD_GRAYSCALE)
    anchor = cv2.resize(source, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    mask = np.zeros_like(anchor)
    cv2.fillConvexPoly(mask, np.rint(PANEL).astype(np.int32), 255)
    # Keep both transcription rectangles away from the registration features.
    mask[265:337] = 0
    sift = cv2.SIFT_create(nfeatures=1600)
    matcher = cv2.BFMatcher()
    keys, desc = sift.detectAndCompute(anchor, mask)
    frames = range(0, 22372, 60)
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-threads', '4', '-ignore_editlist', '1', '-noautorotate',
               '-i', str(out / 'rgb.mp4'), '-vf', r'select=not(mod(n\,60)),transpose=clock,scale=480:640',
               '-fps_mode', 'passthrough', '-pix_fmt', 'gray', '-f', 'rawvideo', 'pipe:1']
    outer = np.float32([[0, 0], [WIDTH - 1, 0], [WIDTH - 1, HEIGHT - 1], [0, HEIGHT - 1]])
    score_size = (412, 50)
    dst = np.float32([[0, 0], [411, 0], [411, 49], [0, 49]])
    rows, candidate_crops = [], {}
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        for frame in frames:
            buffer = process.stdout.read(WIDTH * HEIGHT)
            if len(buffer) != WIDTH * HEIGHT:
                raise ValueError(f'Failed to decode archived presentation frame {frame}')
            gray = np.frombuffer(buffer, np.uint8).reshape(HEIGHT, WIDTH)
            candidate, features = sift.detectAndCompute(gray, None)
            if features is None or len(features) < 2:
                continue
            nn = matcher.knnMatch(desc, features, k=2)
            matches = [a for a, b in nn if a.distance < .75 * b.distance]
            if len(matches) < 16:
                continue
            a = np.float32([keys[m.queryIdx].pt for m in matches])
            b = np.float32([candidate[m.trainIdx].pt for m in matches])
            matrix, inliers = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
            if matrix is None or inliers.sum() < 16:
                continue
            title = cv2.perspectiveTransform(TITLE[None], matrix)[0]
            body = cv2.perspectiveTransform(BODY[None], matrix)[0]
            area = abs(cv2.contourArea(title))
            if not np.isfinite(area) or area < 120 or not cv2.isContourConvex(title):
                continue
            visible = cv2.intersectConvexConvex(title, outer)[0] / area
            if visible < .8:
                continue
            fit = cv2.perspectiveTransform(a[None], matrix)[0]
            res = np.linalg.norm((fit - b)[inliers.ravel() != 0], axis=1)
            width = np.linalg.norm(title[1] - title[0])
            body_area = abs(cv2.contourArea(body))
            body_visible = cv2.intersectConvexConvex(body, outer)[0] / body_area if body_area and cv2.isContourConvex(body) else 0.
            crop = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(title, dst), score_size)
            raw = ocr(crop) if visible >= .99 else ''
            if raw == ANSWER:
                candidate_crops[frame] = crop
            rows.append({'frame': frame, 'time_s': frame / 60, 'inliers': int(inliers.sum()),
                         'fit_median_preview_px': float(np.median(res)), 'title_width_preview_px': float(width),
                         'title_in_frame_fraction': float(visible), 'body_in_frame_fraction': float(body_visible),
                         'ocr_raw_title': raw, 'ocr_exact_title': int(raw == ANSWER),
                         'role': 'archive screen candidate, no pose or split qualification'})
        if process.wait():
            raise ValueError('FFmpeg screen did not finish')
    if not rows:
        raise ValueError('No panel candidate matched the anchor')
    with (out / 'candidate_screen.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    windows = []
    for row in rows:
        if not windows or windows[-1][-1]['frame'] + 180 < row['frame']:
            windows.append([])
        windows[-1].append(row)
    reports = []
    for window in windows:
        readable = [row for row in window if row['ocr_exact_title']]
        best = max(readable, key=lambda row: row['title_width_preview_px']) if readable else None
        if best:
            cv2.imwrite(str(out / f'candidate_title_{best["frame"]:06}.png'), candidate_crops[best['frame']])
        reports.append({'first_frame': window[0]['frame'], 'last_frame': window[-1]['frame'],
                        'matches': len(window), 'exact_title': len(readable), 'best_readable_candidate': best})
    write(out / 'audit.json', {'physical_artifact': 'Ancient tombs of Sai Gon exhibition panel', 'archive': 'mo.zip',
                              'screen_source': 'fadddc42db/rgb.mp4', 'anchor_frame': ANCHOR, 'anchor_sha256': sha(anchor_path),
                              'target_title': ANSWER, 'command': command, 'panel_preview_polygon': PANEL.tolist(),
                              'title_preview_polygon': TITLE.tolist(), 'body_preview_polygon': BODY.tolist(),
                              'sample_count': len(frames), 'candidate_matches': len(rows), 'windows': reports,
                              'status': 'retrospective candidate; requires disjoint role assignment, accurate local camera validation, '
                                        'separate reference answer checks and a matched capped baseline'})
    print(f'Archive candidate: {len(rows)} geometric matches, {len(candidate_crops)} exact title crops, {len(windows)} route windows.')


if __name__ == '__main__':
    main()
