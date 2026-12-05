"""Screen every frame in the charged booth revisit window on frozen development views."""

from argparse import ArgumentParser
from pathlib import Path
from subprocess import PIPE, Popen, check_output

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from prepare_split_or_rescan_booth_joint import (
    OUTPUT as BOOTH, QUALIFICATION, REVISIT, REVISIT_WINDOW, SIZE, TARGETS,
    held_out_flow, native,
)
from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_booth_projection import (
    OUTPUT as PRIOR_PROJECTION, TIGHT, alignment, corners, geometry, image, load_png,
    require, transform, warp_crop,
)
from score_split_or_rescan_stage2 import centered_crop, ocr
from stray_scanner_reconstruct import columns, read_csv


OUTPUT = BOOTH.with_name('stage4_booth_right_photo_coverage_screen_20261201')
KINDS = ('line', 'heading')
DIMENSIONS = {'line': (500, 38), 'heading': (470, 58)}


def frame_stream(command, ids):
    width, height = SIZE
    with Popen(command, stdout=PIPE, stderr=PIPE) as decoder:
        for idx in ids:
            pixels = decoder.stdout.read(width * height * 3)
            require(len(pixels) == width * height * 3, f'Truncated RGB at {idx}')
            yield idx, np.frombuffer(pixels, np.uint8).reshape(height, width, 3)
        require(not decoder.stdout.read(1), 'Unexpected extra video frame')
        require(decoder.wait() == 0, decoder.stderr.read().decode(errors='replace'))


def rectify(gray, uv, kind):
    dim = DIMENSIONS[kind]
    crop_h = cv2.getPerspectiveTransform(uv.astype(np.float32), corners(dim).astype(np.float32))
    return centered_crop(gray, crop_h, dim), crop_h


def sharpness(patch):
    # Normalized gradient energy on the common rectified grid. Compare body text
    # only, using a contrast normalization to reduce the effect of autoexposure.
    patch = patch[3:-3, 12:-12].astype(np.float32)
    lo, hi = np.percentile(patch, [5, 95])
    if hi - lo < 8:
        return 0.
    norm = np.clip((patch - lo) / (hi - lo), 0, 1).astype(np.float32)
    dx, dy = (cv2.Sobel(norm, cv2.CV_32F, x, y, ksize=3) for x, y in ((1, 0), (0, 1)))
    return float(np.mean(dx**2 + dy**2))


def initial_camera(frame, qualified, registrations, positions, rotations, intrinsics):
    if frame in qualified:
        row = qualified[frame]
        return np.asarray(row['world_to_camera'])[:3], np.asarray(row['opencv_K'])
    alignment, translation = registrations[min(registrations, key=lambda i: abs(i - frame))]
    rotation = (alignment @ rotations[frame]).T
    fx, fy, cx, cy = intrinsics[frame]
    return (np.column_stack((rotation, -rotation @ (alignment @ positions[frame] + translation))),
            np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]))


def assess(gray, frame, cam, quads, plane, development, out, package):
    pose, k = np.asarray(cam['pose']), np.asarray(cam['k_opencv'])
    view, rows = {}, []
    for kind, world in quads.items():
        uv, z = project(world, pose, k)
        valid = bool((z > .05).all() and (uv >= 0).all() and (uv < np.array(SIZE) - 1).all())
        view[f'{kind}_covered'] = int(valid)
        view[f'{kind}_width_px'] = float(np.linalg.norm(uv[1] - uv[0]))
        if valid:
            patch, _ = rectify(gray, uv, kind)
            path = out / 'native_text' / f'{package}_{frame:06}_{kind}.png'
            image(path, patch)
            view[f'{kind}_direct_ocr'] = ocr(patch)
            view[f'{kind}_sharpness'] = sharpness(patch)
    if not view['line_covered']:
        return view, rows
    for target_id, target, kind, ref, reference in development:
        h, target_uv, _, error = geometry(
            cam, target, *plane, np.asarray(ref['crop_homography_native']), tuple(ref['dimensions_px']), SIZE)
        patch, support = warp_crop(gray, h, np.asarray(ref['crop_homography_native']),
                                   tuple(ref['dimensions_px']), target_uv, native=True)
        full = bool(support.all())
        path = out / 'development' / f'{package}_{frame:06}_to_{target_id}_{kind}.png'
        image(path, patch)
        value = ocr(patch) if full else ''
        rows.append({'package': package, 'source': frame, 'development_frame': target_id, 'text': kind,
                     'full_coverage': int(full), 'coverage_fraction': float(support.mean()), 'ocr': value,
                     'exact': int(full and value == ref['answer']), 'sharpness': sharpness(patch) if full else None,
                     'ray_error_px': error, 'crop': path.relative_to(out).as_posix(), 'sha256': sha(path),
                     **(alignment(patch, reference) if full else {})})
    return view, rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    out = parser.parse_args().out
    for subdir in ('development', 'native_text'):
        (out / subdir).mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    frozen_file = BOOTH / 'input_freeze.json'
    tight_file = TIGHT / 'protocol.json'
    archive_file = REVISIT / 'rgb.mp4'
    odometry_file = REVISIT / 'odometry.csv'
    handoff_file = QUALIFICATION / 'qualified_cameras.json'
    old_projection = PRIOR_PROJECTION / 'verification.json'
    input_hashes = {str(p): sha(p) for p in (frozen_file, tight_file, archive_file, odometry_file,
                                            handoff_file, old_projection)}
    frozen, protocol = read(frozen_file), read(tight_file)
    require(input_hashes[str(frozen_file)] == protocol['input_sha256'] and
            frozen['targeted_window'] == list(REVISIT_WINDOW), 'Changed booth inputs or archive window')
    panel = frozen['panels']['right']
    roles, cameras = panel['roles'], panel['cameras']
    require(set(roles['fit']) <= set(frozen['fit']) and set(roles['fit']).isdisjoint(frozen['room']),
            'Development views must be isolated from all scoring views')
    left = frozen['panels']['left']['roles']['targeted']
    require(len(left) == len(roles['targeted']) == protocol['max_photos'] == 2, 'Changed photo budget')
    anchor_id = panel['anchor']
    anchor_cam = cameras['fit'][str(anchor_id)]
    a_pose, a_k = np.asarray(anchor_cam['pose']), np.asarray(anchor_cam['k_opencv'])

    def frozen_img(path, digest):
        input_hashes[path] = digest
        return load_png(path, digest, cv2.IMREAD_COLOR)

    development = []
    for idx in roles['fit']:
        entry = cameras['fit'][str(idx)]
        gray = cv2.cvtColor(frozen_img(entry['image'], entry['rgb_sha256']), cv2.COLOR_BGR2GRAY)
        for kind, ref in entry['crops'].items():
            ref_image = centered_crop(gray, np.asarray(ref['crop_homography_native']), tuple(ref['dimensions_px']))
            require(ocr(ref_image) == ref['answer'], f'Changed development text {idx}/{kind}')
            development.append((idx, entry, kind, ref, ref_image))
    require(sum(kind == 'heading' for _, _, kind, _, _ in development) == 1 and len(development) == 5,
            'Unexpected Newscan development crops')
    anchor = cv2.cvtColor(frozen_img(anchor_cam['image'], anchor_cam['rgb_sha256']), cv2.COLOR_BGR2GRAY)
    quads = {kind: np.asarray(panel['quads_world'][kind]) for kind in KINDS}
    points = np.vstack(list(quads.values()))
    center = points.mean(axis=0)
    basis = np.linalg.svd(points - center, full_matrices=False)[2]
    plane = center, basis[:2].T, basis[2]
    require(abs((points - center) @ basis[2]).max() < 1e-8, 'Frozen plane is inconsistent')
    line, heading = (project(quads[kind], a_pose, a_k)[0] for kind in KINDS)
    flow_region = native([[440, 196], [629, 197], [613, 581], [430, 596]])
    target_width = np.linalg.norm(line[1] - line[0])
    odometry = read_csv(odometry_file)
    positions = columns(odometry, 'x', 'y', 'z')
    rotations = Rotation.from_quat(columns(odometry, 'qx', 'qy', 'qz', 'qw')).as_matrix()
    intrinsics = columns(odometry, 'fx', 'fy', 'cx', 'cy')
    handoff = read(handoff_file)
    qualified = {r['frame_id']: r for group in ('targeted', 'unmatched_qualified') for r in handoff[group]}
    registrations = {}
    for idx, row in qualified.items():
        pose = np.asarray(row['world_to_camera'])[:3]
        rotation = pose[:, :3].T @ rotations[idx].T
        registrations[idx] = rotation, -pose[:, :3].T @ pose[:, 3] - rotation @ positions[idx]
    first, last = REVISIT_WINDOW
    ids = range(first, last + 1)
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-threads', '5', '-ignore_editlist', '1',
               '-noautorotate', '-i', str(archive_file), '-vf', rf"select=between(n\,{first}\,{last})",
               '-fps_mode', 'passthrough', '-frames:v', str(len(ids)), '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    csv, pairs, options, baseline = [], [], {}, []
    for idx in roles['targeted']:
        cam = cameras['targeted'][str(idx)]
        gray = cv2.cvtColor(frozen_img(cam['image'], cam['rgb_sha256']), cv2.COLOR_BGR2GRAY)
        view, rows = assess(gray, idx, cam, quads, plane, development, out, 'old')
        pairs.extend(rows)
        baseline.append({'frame': idx, **view})
    comparable = [row for row in baseline if row['line_covered'] and row['heading_covered']]
    require(comparable, 'No previous photo covers both text crops')
    old_sharpness = max(row['line_sharpness'] for row in comparable)
    for idx, bgr in frame_stream(command, ids):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        initial, k = initial_camera(idx, qualified, registrations, positions, rotations, intrinsics)
        fit = held_out_flow(anchor, flow_region, line, heading, gray, k, initial, center, basis[2],
                            a_pose, a_k, reserve_near=True, near_pad=28, fit_band=195)
        row = {'frame': idx, 'pose_pass': 0, 'qualified': 0}
        if fit is not None:
            pose, checks, _, _, n_fit = fit
            checks = checks or {}
            movement = float(np.linalg.norm(pose[:, :3].T @ pose[:, 3] - initial[:, :3].T @ initial[:, 3]))
            width = np.linalg.norm(np.diff(project(quads['line'], pose, k)[0][:2], axis=0))
            stroke = 3 * width / target_width
            pose_pass = (checks.get('count', 0) >= 10 and checks['median'] <= max(.5, .36 * stroke)
                         and checks['p90'] <= max(1., .80 * stroke) and movement <= .16)
            row.update(pose_pass=int(pose_pass), pose_shift_m=movement, fit_inliers=n_fit,
                       near_count=checks.get('count', 0), near_median_px=checks.get('median'),
                       near_p90_px=checks.get('p90'), estimated_stroke_px=stroke)
            cam = {'pose': pose.tolist(), 'k_opencv': k.tolist(), 'checks': checks, 'target_width_px': float(width)}
            # Keep coverage and sharpness for pose failures as well, but only
            # project pose-qualified candidates into development views.
            if pose_pass:
                view, rows = assess(gray, idx, cam, quads, plane, development, out, 'screen')
            else:
                view, rows = {}, []
                for kind, world in quads.items():
                    uv, z = project(world, pose, k)
                    view[f'{kind}_covered'] = int((z > .05).all() and (uv >= 0).all() and
                                                  (uv < np.array(SIZE) - 1).all())
            row.update(view)
            pairs.extend(rows)
            line_scores = [r for r in rows if r['text'] == 'line']
            heading_scores = [r for r in rows if r['text'] == 'heading']
            line_exact = sum(r['exact'] for r in line_scores)
            anchor_exact = any(r['exact'] for r in line_scores if r['development_frame'] == anchor_id)
            correlations = [r['highpass_corr_at_zero'] for r in line_scores if r['full_coverage']]
            row.update(dev_line_exact=line_exact, dev_heading_exact=sum(r['exact'] for r in heading_scores),
                       dev_line_corr=float(np.mean(correlations)) if correlations else None)
            if rows and all(r['full_coverage'] for r in rows) and view['line_covered'] and view['heading_covered']:
                used_sharpness = view['line_sharpness']
                row['relative_line_sharpness'] = used_sharpness / old_sharpness
                if anchor_exact and line_exact >= 2 and row['dev_heading_exact'] == 1 and used_sharpness > old_sharpness:
                    row['qualified'] = 1
                    options[idx] = cam, row
        csv.append(row)
        if (idx - first + 1) % 40 == 0:
            print(f'Screened {idx - first + 1}/{len(ids)} revisit frames', flush=True)
    # Rank by exact development reads, aligned text correlation, then gradient
    # energy. Prefer temporal separation among passing frames when possible.
    rank = sorted(options, key=lambda i: (-options[i][1]['dev_line_exact'], -options[i][1]['dev_line_corr'],
                                          -options[i][1]['relative_line_sharpness'], i))
    selected = []
    if len(rank) >= protocol['max_photos']:
        selected = [rank[0], next((i for i in rank[1:] if abs(i - rank[0]) >= 6), rank[1])]
        selected.sort()
    saved = {}
    if selected:
        dest = out / 'photos'
        dest.mkdir(exist_ok=True)
        select = '+'.join(rf'eq(n\,{i})' for i in selected)
        selected_command = command[:command.index('-vf')] + ['-vf', f'select={select}', '-fps_mode', 'passthrough',
                                                               '-frames:v', str(len(selected)), '-pix_fmt', 'bgr24',
                                                               '-f', 'rawvideo', '-']
        for idx, bgr in frame_stream(selected_command, selected):
            path = dest / f'right_{idx:06}.png'
            image(path, bgr)
            cam, row = options[idx]
            check_view, check_rows = assess(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), idx, cam, quads, plane,
                                            development, out, 'selected_redecode')
            require(check_view['line_sharpness'] == row['line_sharpness'] and
                    [r['sha256'] for r in check_rows] == [r['sha256'] for r in pairs
                     if r['package'] == 'screen' and r['source'] == idx], 'Selected decode changed the crops')
            saved[str(idx)] = {**cam, 'image': str(path), 'rgb_sha256': sha(path)}
    require([r['frame'] for r in csv] == list(ids), 'Incomplete archive screen')
    for name, rows in (('frames.csv', csv), ('development_scores.csv', pairs), ('prior_photos.csv', baseline)):
        fields = list(dict.fromkeys(k for row in rows for k in row))
        csv_rows(out / name, [{k: row.get(k) for k in fields} for row in rows])
    summary = {'window_inclusive': list(REVISIT_WINDOW), 'archive_seconds': protocol['archive_seconds'],
               'fit_only_development_frames': roles['fit'], 'input_sha256': input_hashes,
               'left_pair': left, 'prior_right_pair': roles['targeted'], 'screened_frames': len(csv),
               'pose_pass': sum(r['pose_pass'] for r in csv),
               'pose_and_both_source_crops': sum(r['pose_pass'] and r.get('line_covered', 0) and
                                                 r.get('heading_covered', 0) for r in csv),
               'qualified_ranked_right_frames': rank, 'selected_right_pair': selected, 'right_cameras': saved,
               'full_coverage_benchmark_frames': [row['frame'] for row in comparable],
               'minimum_line_sharpness_exclusive': old_sharpness, 'gaussian_updates_during_screen': 0,
               'opencv': cv2.__version__, 'tesseract': check_output(['tesseract', '--version'], text=True).splitlines()[0],
               'decode_command': command, 'screen_code_sha256': sha(Path(__file__)),
               'csv_sha256': {p.name: sha(p) for p in sorted(out.glob('*.csv'))}}
    write(out / 'selection.json', summary)
    print(f"Pose-qualified {summary['pose_pass']}/{len(csv)}. Fully covering {summary['pose_and_both_source_crops']}. "
          f'Qualified {rank}. Selected {selected}', flush=True)


if __name__ == '__main__':
    main()
