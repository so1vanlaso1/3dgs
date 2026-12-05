"""Qualify two exhibition panels and build a single fit-only gallery scene."""

import argparse
import csv
from pathlib import Path
import subprocess
from zipfile import ZipFile

import cv2
import numpy as np

from audit_split_or_rescan_stage4_archive import held_out_flow, title_band, to_native
from prepare_split_or_rescan_stage4_tombs import OUTPUT as TOMBS, SCREEN, SIZE, records
from register_split_or_rescan_stage2 import backproject, camera, local_fit, on_plane, pnp, project, read, sha, view, write
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_stage2 import ocr
from stray_quality_cache import build_cache
from stray_quality_fusion import fuse


OUTPUT = TOMBS.with_name('stage4_joint_room_20261130')
ODOMETRY = SCREEN.parent.parent / 'archive_revisit_20261130/fadddc42db/odometry.csv'
ANCHOR = 8900
POLYGON = to_native([[106, 48], [433, 47], [400, 578], [144, 605]])
TITLE = to_native([[198, 276], [399, 275], [397, 297], [201, 297]])
BODY = to_native([[161, 382], [375, 381], [371, 406], [163, 407]])
ANSWER = 'The Mummy of Xom Cai'
CROP = (620, 72)
MUMMY_WINDOWS = {
    'fit': (8878, 8942, 4),
    'targeted': (9274, 9318, 3),
    'wide': (12324, 12362, 4),
    'score_1': (8978, 9035, 4),
    'score_2': (12290, 12321, 2),
}
TOMBS_WINDOWS = {'targeted': [6660, 6840], 'wide': [6150, 6270]}
ROOM_HOLDOUT = (620, 1625, 2200, 3350, 4770, 8580, 9470, 10000, 11390, 12140,
                13165, 13525, 15130, 16000, 16660, 17640, 18460, 19630, 20590, 21740)


def decode(frames, folder):
    folder.mkdir(exist_ok=True)
    missing = [frame for frame in frames if not (folder / f'{frame:06}.png').is_file()]
    if not missing:
        return
    filt = folder / 'select.filter'
    filt.write_text("select='" + '+'.join(f'eq(n,{frame})' for frame in missing) + "'", encoding='ascii')
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-threads', '5', '-ignore_editlist', '1', '-noautorotate',
               '-i', str(SCREEN / 'rgb.mp4'), '-/filter:v', str(filt), '-fps_mode', 'passthrough',
               '-frames:v', str(len(missing)), '-compression_level', '3', str(folder / 'temporary_%03d.png')]
    write(folder / 'decode_command.json', command)
    subprocess.run(command, check=True)
    for index, frame in enumerate(missing, 1):
        (folder / f'temporary_{index:03}.png').replace(folder / f'{frame:06}.png')


def lidar_plane(archive, frame, polygon, pose, matrix):
    depth, confidence = [cv2.imdecode(np.frombuffer(archive.read(f'fadddc42db/{folder}/{frame:06}.png'), np.uint8),
                                      cv2.IMREAD_UNCHANGED) for folder in ('depth', 'confidence')]
    roi = np.zeros_like(confidence, dtype=np.uint8)
    cv2.fillConvexPoly(roi, np.rint(polygon / 7.5).astype(np.int32), 1)
    roi = cv2.erode(roi, np.ones((3, 3), np.uint8))
    yy, xx = np.where((roi > 0) & (confidence == 2) & (depth >= 300) & (depth <= 4000))
    world = backproject(np.column_stack((xx, yy)) * 7.5, depth[yy, xx] / 1000., pose, matrix)
    for _ in range(3):
        center = world.mean(axis=0)
        normal = np.linalg.svd(world - center, full_matrices=False)[2][-1]
        residual = np.abs((world - center) @ normal)
        world = world[residual <= max(.008, np.median(residual) * 3.5)]
    if len(world) < 100:
        raise ValueError('The Mummy panel lacks high-confidence fit-only depth support')
    return center, normal, len(world), float(np.median(np.abs((world - center) @ normal)) * 1000)


def warp(gray, quad):
    w, h = CROP
    transform = cv2.getPerspectiveTransform(quad.astype(np.float32), np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]))
    return cv2.warpPerspective(gray, transform, CROP)


def screen(out, data):
    selected = {role: list(range(first, last + 1, stride)) for role, (first, last, stride) in MUMMY_WINDOWS.items()}
    selected['fit'] = sorted(set(selected['fit']) | {ANCHOR})
    images = out / 'mummy_native'
    crops = out / 'mummy_crops'
    crops.mkdir(exist_ok=True)
    decode(sorted({frame for group in selected.values() for frame in group}), images)
    anchor = cv2.imread(str(images / f'{ANCHOR:06}.png'), cv2.IMREAD_GRAYSCALE)
    anchor_pose, anchor_k = view(data[ANCHOR]), camera(data[ANCHOR])
    with ZipFile('mo.zip') as archive:
        center, normal, points, residual = lidar_plane(archive, ANCHOR, POLYGON, anchor_pose, anchor_k)
    panel, title = [on_plane(quad, anchor_pose, anchor_k, center, normal) for quad in (POLYGON, TITLE)]
    mask = np.zeros_like(anchor)
    cv2.fillConvexPoly(mask, np.rint(POLYGON).astype(np.int32), 255)
    sift = cv2.SIFT_create(nfeatures=4500, contrastThreshold=.016)
    key, desc = sift.detectAndCompute(anchor, mask)
    uv = np.asarray([point.pt for point in key])
    world = on_plane(uv, anchor_pose, anchor_k, center, normal)
    withheld = title_band(uv, TITLE, 22) | title_band(uv, BODY, 32) | (np.arange(len(uv)) % 5 == 0)
    source_crop = warp(anchor, TITLE)
    binary = cv2.threshold(source_crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    skeleton = (distance == cv2.dilate(distance, np.ones((3, 3), np.uint8))) & (distance > 0)
    stroke_per_width = 2 * float(np.median(distance[skeleton])) / CROP[0]
    matcher = cv2.BFMatcher()
    ledger, poses = [], {}
    for role, group in selected.items():
        for frame in group:
            path = images / f'{frame:06}.png'
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            pose, k = view(data[frame]), camera(data[frame])
            key2, desc2 = sift.detectAndCompute(gray, None)
            matches = [a for a, b in matcher.knnMatch(desc, desc2, k=2) if a.distance < .72 * b.distance]
            ids = np.asarray([match.queryIdx for match in matches], dtype=int)
            observed = np.asarray([key2[match.trainIdx].pt for match in matches])
            training = ~withheld[ids]
            if training.sum() >= 24:
                guess, inliers = pnp(world[ids][training], observed[training], k, radius=4.)
                if guess is not None and len(inliers) >= 24:
                    pose = local_fit(world[ids][training][inliers], observed[training][inliers], k, guess)
            flow = held_out_flow(anchor, POLYGON, TITLE, BODY, gray, k, pose, center, normal, anchor_pose, anchor_k,
                                 reserve_near=True, near_pad=18, fit_band=145)
            row = {'frame': frame, 'role': role, 'sift_matches': len(matches), 'flow_fit': 0, 'check_count': 0,
                   'median_px': '', 'p90_px': '', 'stroke_px': '', 'ocr': '', 'pose_pass': False,
                   'qualified': False, 'source_sha256': sha(path)}
            if flow is not None and flow[1]:
                pose, check, _, _, count = flow
                box, z = project(title, pose, k)
                valid = (z > .05).all() and (box >= 0).all() and (box < np.asarray(SIZE) - 1).all()
                stroke = stroke_per_width * np.linalg.norm(box[1] - box[0])
                pose_pass = bool(valid and check['count'] >= 6 and check['median'] <= .265625 * stroke and check['p90'] <= .6 * stroke)
                row.update(flow_fit=count, check_count=check['count'], median_px=check['median'], p90_px=check['p90'],
                           stroke_px=float(stroke), pose_pass=pose_pass)
                if valid:
                    crop = warp(gray, box)
                    raw = ocr(crop)
                    cv2.imwrite(str(crops / f'{frame:06}.png'), crop)
                    row.update(ocr=raw, qualified=pose_pass and raw == ANSWER)
                if pose_pass:
                    poses[str(frame)] = {'pose': pose.tolist(), 'k_opencv': k.tolist(), 'title_checks': check,
                                         'image': str(path), 'stroke_px': float(stroke)}
            ledger.append(row)
    csv_rows(out / 'mummy_screen.csv', ledger)
    write(out / 'mummy_screen.json', {'panel_world': panel.tolist(), 'title_world': title.tolist(), 'answer': ANSWER,
                                    'dimensions': CROP, 'anchor': ANCHOR, 'depth_inliers': points,
                                    'lidar_median_residual_mm': residual, 'cameras': poses, 'windows': MUMMY_WINDOWS})
    print({role: [row['frame'] for row in ledger if row['role'] == role and row['qualified']] for role in selected}, flush=True)


def prepare_geometry(out, freeze):
    source = out / 'source'
    audit = out / 'dataset_audit'
    splits = out / 'splits'
    for path in (source, audit, splits, source / 'depth', source / 'confidence'):
        path.mkdir(exist_ok=True)
    (source / 'odometry.csv').write_bytes(ODOMETRY.read_bytes())
    tomb = read(TOMBS / 'gate.json')
    mummy = read(out / freeze['mummy_fit_pose_file'])
    with (out / freeze['mummy_fit_audit_file']).open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    mummy_pass = {int(r['frame']): r for r in rows if r['qualified'] == 'True'}
    if len(freeze['mummy_fit']) < 3 or not set(freeze['mummy_fit']).issubset(mummy_pass):
        raise ValueError('Frozen Mummy fit views failed the pose and source gate')
    tomb_fit = tomb['qualified_fit_frames']
    with (source / 'odometry.csv').open(encoding='utf-8-sig') as stream:
        frame_count = sum(1 for _ in stream) - 1
    gallery = [frame for frame in range(100, frame_count - 150, 180)
               if not 6080 <= frame <= 8050 and not 8850 <= frame <= 9350 and not 12240 <= frame <= 12405]
    room = sorted(set(ROOM_HOLDOUT) | set(tomb['room_holdout']))
    gallery = [frame for frame in gallery if min(abs(frame - holdout) for holdout in room) > 25]
    fit = sorted(set(tomb_fit) | set(freeze['mummy_fit']) | set(gallery))
    reserved = (set(range(6080, 8051)) | set(range(8850, 9351)) | set(range(12240, 12406))) - set(freeze['mummy_fit'])
    if not set(fit).isdisjoint(set(room) | reserved):
        raise ValueError('Fit geometry and held-out frames overlap')
    with np.load(TOMBS / 'corrected_fit_poses.npz') as item:
        positions = item['positions_m'].copy()
        rotations = item['camera_to_world_rotation'].copy()
    for frame in freeze['mummy_fit']:
        pose = np.asarray(mummy['cameras'][str(frame)]['pose'])
        rotations[frame] = pose[:, :3].T
        positions[frame] = -rotations[frame] @ pose[:, 3]
    corrected = out / 'corrected_fit_poses.npz'
    np.savez_compressed(corrected, positions_m=positions, camera_to_world_rotation=rotations)
    write(audit / 'preflight.json', {'native_rgb_size': SIZE, 'archive': 'mo.zip', 'capture_id': 'fadddc42db'})
    write(splits / 'frame_split.json', {'fit': fit, 'heldout': room, 'withheld': sorted(set(room) | reserved)})
    build_cache(out, SCREEN)
    with ZipFile('mo.zip') as archive:
        for frame in fit + room:
            for folder in ('depth', 'confidence'):
                name = f'{frame:06}.png'
                (source / folder / name).write_bytes(archive.read(f'fadddc42db/{folder}/{name}'))
    fuse(out, source, out / 'geometry', .018, corrected, False)
    write(out / 'fit_receipt.json', {'fit': fit, 'room_holdout': room, 'gallery_fit': gallery,
                                     'fit_freeze_sha256': sha(out / 'fit_freeze.json'),
                                     'corrected_fit_poses_sha256': sha(corrected),
                                     'fit_calibration_sha256': sha(out / freeze['mummy_fit_pose_file'])})


def prepare(out, freeze):
    fit_freeze = read(out / 'fit_freeze.json')
    fit_record = read(out / 'fit_receipt.json')
    initial_mummy = read(out / fit_freeze['mummy_fit_pose_file'])
    mummy = read(out / 'mummy_screen.json')
    # The fit-only LiDAR anchor and reported physical crop stay the same across pose retries.
    if not np.allclose(initial_mummy['panel_world'], mummy['panel_world'], atol=1e-8):
        raise ValueError('The fit-only target surface changed after the fit freeze')
    if sha(out / 'fit_freeze.json') != fit_record['fit_freeze_sha256']:
        raise ValueError('The frozen gallery fit changed')
    with (out / 'mummy_screen.csv').open(encoding='utf-8', newline='') as stream:
        rows = {int(r['frame']): r for r in csv.DictReader(stream)}
    fit_ocr = []
    for frame in fit_freeze['mummy_fit']:
        record = initial_mummy['cameras'][str(frame)]
        path = Path(record['image'])
        quad, _ = project(np.asarray(mummy['title_world']), np.asarray(record['pose']), np.asarray(record['k_opencv']))
        raw = ocr(warp(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), quad))
        fit_ocr.append({'frame': frame, 'ocr': raw, 'exact': raw == mummy['answer'], 'sha256': sha(path)})
    exact_initial = [row['frame'] for row in fit_ocr if row['exact']]
    if len(exact_initial) < 3:
        raise ValueError('Frozen Mummy fit did not retain three exact source reads under the final crop')
    csv_rows(out / 'mummy_frozen_initial_ocr.csv', fit_ocr)
    for role, frames in freeze['mummy_roles'].items():
        for frame in frames:
            required = 'pose_pass' if role == 'wide' else 'qualified'
            if rows[frame][required] != 'True':
                raise ValueError(f'Frozen Mummy frame {frame} failed the {role} gate')
    tomb = read(TOMBS / 'gate.json')
    tomb_roles = tomb['auxiliary_ids']
    tomb_aux = read(SCREEN / 'metric_flow_expanded/metric_screen.json')['cameras']
    mummy_frames = sum(freeze['mummy_roles'].values(), [])
    auxiliary = sum(tomb_roles.values(), []) + mummy_frames
    split = read(out / 'splits/frame_split.json')
    if len(set(auxiliary)) != len(auxiliary) or not set(auxiliary).issubset(split['withheld']) or not set(auxiliary).isdisjoint(split['heldout']):
        raise ValueError('Supplemental, held-out detail and room views must be disjoint')

    def with_source(frame):
        return {**tomb_aux[str(frame)], 'image': str(SCREEN / 'metric_pose_screen' / f'{frame:06}.png')}

    write(out / 'preparation.json', {
        'capture_id': 'fadddc42db', 'room': 'Ancient Tombs gallery, including both installed exhibition panels',
        'fit': fit_record['fit'], 'room_holdout': fit_record['room_holdout'], 'gallery_fit': fit_record['gallery_fit'],
        'geometry_metrics_sha256': sha(out / 'geometry/metrics.json'),
        'input_freeze_sha256': sha(out / 'input_freeze.json'), 'camera_split_sha256': sha(out / 'geometry/camera_split.npz'),
        'panels': {
            'tombs': {'panel_world': tomb['panel_world'], 'title_world': tomb['title_world'], 'answer': tomb['title_answer'],
                      'dimensions': [620, 75], 'fit': tomb['qualified_fit_frames'], 'exact_fit': tomb['exact_fit_title'], 'roles': tomb_roles,
                      'windows': TOMBS_WINDOWS, 'cameras': {str(f): with_source(f) for f in sum(tomb_roles.values(), [])}},
            'mummy': {'panel_world': mummy['panel_world'], 'title_world': mummy['title_world'], 'answer': mummy['answer'],
                      'dimensions': mummy['dimensions'], 'fit': fit_freeze['mummy_fit'], 'exact_fit': exact_initial,
                      'roles': freeze['mummy_roles'], 'windows': freeze['mummy_windows'],
                      'cameras': {str(f): mummy['cameras'][str(f)] for f in sum(freeze['mummy_roles'].values(), [])}},
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--geometry', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    if args.geometry:
        prepare_geometry(args.output, read(args.output / 'fit_freeze.json'))
    elif args.fit:
        prepare(args.output, read(args.output / 'input_freeze.json'))
    else:
        screen(args.output, records(ODOMETRY))


if __name__ == '__main__':
    main()
