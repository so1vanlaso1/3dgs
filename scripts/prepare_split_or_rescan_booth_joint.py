"""Freeze two booth text regions and a denser, disjoint Newscan fit."""

import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from zstandard import ZstdCompressor

from audit_split_or_rescan_stage4_archive import held_out_flow
from iphone_rescan_alignment import NativeFrames, rgb_depth
from register_split_or_rescan_stage2 import (
    STAGE1, backproject, on_plane, project, read, sha, write,
)
from run_split_or_rescan_stage3 import QUALIFICATION, csv_rows
from score_split_or_rescan_stage2 import centered_crop, ocr
from stray_quality_fusion import fuse
from stray_scanner_reconstruct import columns, read_csv


ROOT = Path('results/iphone_rescan_v2')
SOURCE = ROOT / 'raw/e1cfcfffe4'
OUTPUT = STAGE1.with_name('stage4_booth_joint_20261130')
SIZE = (1920, 1440)
CALIBRATION = STAGE1 / 'geometry/camera_split.npz'
REVISIT_WINDOW = (864, 1064)
REVISIT = STAGE1.with_name('archive_revisit_20261130') / '710d9d02a3'
TARGETS = {
    'left': {
        'anchor': 2250, 'panel': [[189, 303], [458, 305], [441, 758], [201, 756]],
        'line': [[214, 631], [421, 631], [420, 645], [214, 645]],
        'heading': [[209, 303], [430, 305], [429, 333], [209, 330]],
        'answer': 'into the hidden depths of its', 'heading_answer': 'AN INTERACTIVE',
        'score_candidates': [2277, 11582, 118, 13022],
        'fit_windows': [[72, 166], [2200, 2254], [11536, 11555], [13046, 13095]],
    },
    'right': {
        'anchor': 10008, 'panel': [[433, 212], [638, 216], [613, 581], [430, 596]],
        'line': [[446, 398], [605, 392], [605, 408], [446, 415]],
        'heading': [[481, 190], [597, 192], [597, 216], [480, 214]],
        'answer': 'Interactive Models, heritage', 'heading_answer': 'DISCOVER',
        'score_candidates': [11702, 10022],
        'fit_windows': [[9900, 10004], [10046, 10098], [11655, 11676], [11729, 11768]],
    },
}


def native(points):
    upright = (np.asarray(points, dtype=float) + .5) * 2 - .5
    return np.column_stack((upright[:, 1], SIZE[1] - 1 - upright[:, 0]))


def capture_camera(data, frame):
    rotation = data['camera_to_world_rotation'][frame].T
    position = data['positions_m'][frame]
    fx, fy, cx, cy = data['intrinsics_native_px'][frame]
    return np.column_stack((rotation, -rotation @ position)), np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])


def fit_plane(frame, quad, pose, k):
    depth, confidence = rgb_depth(SOURCE, frame)
    y, x = np.where((depth >= 250) & (depth <= 5000) & (confidence == 2))
    uv = np.column_stack((x, y)) * np.array(SIZE) / depth.shape[::-1]
    use = np.array([cv2.pointPolygonTest(quad.astype(np.float32), tuple(p), False) >= 0 for p in uv])
    world = backproject(uv[use], depth[y[use], x[use]] * .001, pose, k)
    if len(world) < 80:
        raise ValueError(f'Insufficient fit LiDAR on booth panel at {frame}')
    for _ in range(3):
        center = np.median(world, axis=0)
        normal = np.linalg.svd(world - center, full_matrices=False)[2][-1]
        error = np.abs((world - center) @ normal)
        world = world[error <= max(.003, 3 * np.median(error))]
    if len(world) < 50:
        raise ValueError(f'Insufficient in-plane fit LiDAR on booth panel at {frame}')
    return center, normal, len(world), float(np.median(np.abs((world - center) @ normal)))


def crop(gray, quad, dimensions):
    w, h = dimensions
    transform = cv2.getPerspectiveTransform(np.asarray(quad, np.float32), np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]))
    return centered_crop(gray, transform, dimensions), transform


def revisit_candidates(out):
    handoff = read(QUALIFICATION / 'qualified_cameras.json')
    qualified = {r['frame_id']: r for k in ('targeted', 'unmatched_qualified') for r in handoff[k]}
    odometry = read_csv(REVISIT / 'odometry.csv')
    positions = columns(odometry, 'x', 'y', 'z')
    rotations = Rotation.from_quat(columns(odometry, 'qx', 'qy', 'qz', 'qw')).as_matrix()
    intrinsics = columns(odometry, 'fx', 'fy', 'cx', 'cy')
    converted = []
    for idx, row in qualified.items():
        pose = np.asarray(row['world_to_camera'])[:3]
        alignment = pose[:, :3].T @ rotations[idx].T
        translation = -pose[:, :3].T @ pose[:, 3] - alignment @ positions[idx]
        converted.append((idx, alignment, translation))
    ids = sorted(set(range(*REVISIT_WINDOW, 8)) | set(qualified))
    files = out / 'revisit_rgb'
    files.mkdir(exist_ok=True)
    missing = [i for i in ids if i not in qualified and not (files / f'{i:06}.png').exists()]
    if missing:
        select = files / 'select.filter'
        select.write_text("select='" + '+'.join(f'eq(n,{frame})' for frame in missing) + "'", encoding='ascii')
        command = ['ffmpeg', '-nostdin', '-v', 'error', '-threads', '5', '-ignore_editlist', '1', '-noautorotate',
                   '-i', str(REVISIT / 'rgb.mp4'), '-/filter:v', str(select), '-fps_mode', 'passthrough',
                   '-frames:v', str(len(missing)), '-compression_level', '3', str(files / 'decode_%03d.png')]
        write(files / 'decode_command.json', command)
        subprocess.run(command, check=True)
        for n, idx in enumerate(missing, 1):
            (files / f'decode_{n:03}.png').replace(files / f'{idx:06}.png')
    for idx in set(ids) - set(qualified):
        _, alignment, translation = min(converted, key=lambda a: abs(a[0] - idx))
        rotation = (alignment @ rotations[idx]).T
        pose = np.column_stack((rotation, -rotation @ (alignment @ positions[idx] + translation)))
        fx, fy, cx, cy = intrinsics[idx]
        file = files / f'{idx:06}.png'
        qualified[idx] = {'image_path': str(file), 'image_file_sha256': sha(file), 'world_to_camera': pose.tolist(),
                          'opencv_K': [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]}
    return qualified


def screen(out, name, config, data, primary, photos, old_fit, room):
    frame = config['anchor']
    a_pose, a_k = capture_camera(data, frame)
    a_gray = cv2.cvtColor(primary[frame], cv2.COLOR_RGB2GRAY)
    panel, line, heading = (native(config[key]) for key in ('panel', 'line', 'heading'))
    # The right panel's decorative shoulder intrudes at the top. Reserve a visible
    # fit region including the first heading line and keep the loss on the cream panel.
    flow_region = native(config['panel'] if name == 'left' else [[440, 196], [629, 197], [613, 581], [430, 596]])
    center, normal, lidar_count, lidar_error = fit_plane(frame, panel, a_pose, a_k)
    quads = {key: on_plane(quad, a_pose, a_k, center, normal)
             for key, quad in [('panel', panel), ('line', line), ('heading', heading)]}
    dimensions = {'line': (500, 38), 'heading': (470, 58)}
    positions = data['timestamps_s']
    near_room = {i for i in primary.ids if np.min(np.abs(positions[room] - positions[i])) < .40}
    candidates = sorted({i for i in primary.ids if any(a <= i <= b for a, b in config['fit_windows'])} - set(room) - near_room)
    # Left and right score choices are frozen by source quality and local alignment only.
    records, audit = {}, []
    frame_dir = out / 'inputs' / name
    frame_dir.mkdir(parents=True, exist_ok=True)
    source_groups = [('fit', sorted(set(candidates) | {frame})), ('score', config['score_candidates']), ('targeted', sorted(photos))]
    for role, ids in source_groups:
        for idx in ids:
            line_variant = (native([[449, 399], [603, 393], [603, 408], [449, 415]])
                            if name == 'right' and role == 'score' and idx == 11702 else line)
            world_line = on_plane(line_variant, a_pose, a_k, center, normal)
            if role == 'targeted':
                photo = photos[idx]
                bgr = cv2.imread(photo['image_path'], cv2.IMREAD_COLOR)
                pose, k = np.asarray(photo['world_to_camera'])[:3], np.asarray(photo['opencv_K'])
                if sha(Path(photo['image_path'])) != photo['image_file_sha256']:
                    raise ValueError(f'Changed Newscan revisit RGB {idx}')
            else:
                bgr = cv2.cvtColor(primary[idx], cv2.COLOR_RGB2BGR)
                pose, k = capture_camera(data, idx)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            fitted = held_out_flow(a_gray, flow_region, line_variant, heading, gray, k, pose, center, normal, a_pose, a_k,
                                   reserve_near=True, near_pad=28, fit_band=195) if idx != frame or role != 'fit' else None
            check = (fitted[1] or {}) if fitted else {}
            active_pose = fitted[0] if fitted else pose
            px, z = project(world_line, active_pose, k)
            width = float(np.linalg.norm(px[1] - px[0]))
            scale = width / np.linalg.norm(line[1] - line[0])
            # Width is a conservative 3 native pixels at the fit anchor, scaled by projection.
            stroke = float(scale * 3)
            valid = bool((z > .05).all() and (px >= 0).all() and (px < np.array(SIZE) - 1).all())
            movement = float(np.linalg.norm(active_pose[:, :3].T @ active_pose[:, 3] - pose[:, :3].T @ pose[:, 3]))
            checks = bool(check.get('count', 0) >= 10 and check['median'] <= max(.5, .36 * stroke)
                          and check['p90'] <= max(1., .80 * stroke) and movement <= .16)
            if idx == frame and role == 'fit':
                checks = True
            variant = {}
            strings = {'line': '', 'heading': ''}
            if valid:
                for key in ('line', 'heading'):
                    uv, depth = project(world_line if key == 'line' else quads[key], active_pose, k)
                    if (depth <= .05).any() or (uv < 0).any() or (uv >= np.asarray(SIZE) - 1).any():
                        continue
                    view, warp = crop(gray, uv, dimensions[key])
                    strings[key] = ocr(view)
                    path = frame_dir / f'{role}_{idx:06}_{key}.png'
                    cv2.imwrite(str(path), view)
                    variant[key] = {'crop_homography_native': warp.tolist(), 'dimensions_px': list(dimensions[key]),
                                    'answer': config['answer' if key == 'line' else 'heading_answer'],
                                    'reference_crop_sha256': sha(path), 'crop': str(path)}
            exact = strings['line'] == config['answer']
            qualified = bool(valid and exact and checks)
            audit.append({'role': role, 'frame': idx, 'ocr': strings['line'], 'heading_ocr': strings['heading'],
                          'exact': int(exact), 'pose_pass': int(checks), 'qualified': int(qualified),
                          'near_check_count': check.get('count', 0), 'near_median_px': check.get('median'),
                          'near_p90_px': check.get('p90'), 'estimated_stroke_px': stroke, 'pose_shift_m': movement})
            if qualified:
                path = frame_dir / f'{role}_{idx:06}.png'
                cv2.imwrite(str(path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                records[role, idx] = {'image': str(path), 'rgb_sha256': sha(path), 'pose': active_pose.tolist(),
                                      'k_opencv': k.tolist(), 'checks': check, 'target_width_px': width,
                                      'crops': {key: value for key, value in variant.items() if strings[key] == value['answer']}}
    csv_rows(out / f'{name}_input_screen.csv', audit)
    chosen = {}
    for role in ('fit', 'score', 'targeted'):
        chosen[role] = [idx for (group, idx) in records if role == group]
    # Prefer the prespecified separate returns for scoring and wider text projection for photos.
    chosen['score'] = chosen['score'][:2]
    chosen['targeted'] = sorted(sorted(chosen['targeted'], key=lambda i: -records['targeted', i]['target_width_px'])[:2])
    return {'answer': config['answer'], 'anchor': frame, 'quads_world': {k: v.tolist() for k, v in quads.items()},
            'lidar': {'count': lidar_count, 'median_plane_error_m': lidar_error}, 'roles': chosen,
            'already_in_wide_fit': sorted(set(old_fit) & set(chosen['fit'])),
            'cameras': {role: {str(idx): records[role, idx] for idx in ids} for role, ids in chosen.items()}}


def copy_rgb_cache(out, primary, frames):
    audit = out / 'dataset_audit'
    audit.mkdir(exist_ok=True)
    name = audit / 'native_rgb.zst'
    if name.exists() and read(audit / 'native_rgb_frames.json') == frames:
        return
    offsets = [0]

    def compress(frame):
        return ZstdCompressor(level=1, write_checksum=True).compress(primary[frame])

    with name.with_suffix('.partial').open('wb') as stream, ThreadPoolExecutor(4) as pool:
        for first in range(0, len(frames), 16):
            for packet in pool.map(compress, frames[first:first + 16]):
                stream.write(packet)
                offsets.append(offsets[-1] + len(packet))
    np.save(audit / 'native_rgb_offsets.npy', offsets)
    write(audit / 'native_rgb_frames.json', frames)
    name.with_suffix('.partial').replace(name)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen-only', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(3)
    out = OUTPUT
    out.mkdir(exist_ok=True)
    primary = NativeFrames(ROOT / 'dataset_audit', SIZE)
    old = read(STAGE1 / 'splits/frame_split.json')
    room, old_fit = old['heldout'], old['fit']
    if not (out / 'input_freeze.json').exists():
        data = dict(np.load(CALIBRATION))
        photos = revisit_candidates(out)
        panels = {name: screen(out, name, config, data, primary, photos, old_fit, room)
                  for name, config in TARGETS.items()}
        write(out / 'input_screen.json', panels)
        for name, panel in panels.items():
            print(name, panel['roles'], flush=True)
            if len(panel['roles']['fit']) < 2 or len(panel['roles']['score']) != 2 or len(panel['roles']['targeted']) != 2:
                raise ValueError(f'{name} did not qualify enough independent inputs')
        original = read(ROOT / 'splits/frame_split.json')
        held = sorted(set(room) | set(sum([p['roles']['score'] for p in panels.values()], [])))
        close = set(sum([p['roles']['fit'] for p in panels.values()], []))
        time = data['timestamps_s']
        general = [i for i in original['fit'] if i not in old_fit and i not in held and i not in close
                   and min(abs(time[held] - time[i])) >= .40]
        # Limit unscreened close board samples to the source-qualified frames. Additional
        # coverage comes from the rest of the original walkthrough.
        board = np.concatenate([np.asarray(p['quads_world']['panel']) for p in panels.values()])
        off_board = []
        for idx in general:
            pose, k = capture_camera(data, idx)
            uv, z = project(board, pose, k)
            near = np.linalg.norm(data['positions_m'][idx] - board.mean(axis=0)) < 2.15
            visible = (z > .05).any() and (uv.max(axis=0) >= 0).all() and (uv.min(axis=0) < SIZE).all()
            if not (near and visible):
                off_board.append(idx)
        added = set(np.asarray(off_board)[np.unique(np.rint(np.linspace(0, len(off_board)-1, 300)).astype(int))].tolist())
        fit = sorted(set(old_fit) | added | close)
        if not set(fit).isdisjoint(held) or not set(fit) <= set(primary.ids):
            raise ValueError('Frozen booth roles overlap or refer to missing original RGB')
        write(out / 'input_freeze.json', {'primary_capture': 'newscan.zip/e1cfcfffe4',
                                         'revisit_capture': '710d9d02a3.zip/710d9d02a3', 'panels': panels,
                                         'original_fit': old_fit, 'fit': fit, 'room': held,
                                         'shared_room': room, 'added_room': sorted(added), 'added_text': sorted(close - set(old_fit)),
                                         'targeted_window': list(REVISIT_WINDOW), 'voxel_m': .01,
                                         'stage1_calibration_sha256': sha(CALIBRATION),
                                         'screen_sha256': {name: sha(out / f'{name}_input_screen.csv') for name in TARGETS},
                                         'code_sha256': sha(Path(__file__))})
    if args.screen_only:
        return
    frozen = read(out / 'input_freeze.json')
    (out / 'splits').mkdir(exist_ok=True)
    write(out / 'splits/frame_split.json', {'fit': frozen['fit'], 'heldout': frozen['room'], 'withheld': frozen['room']})
    copy_rgb_cache(out, primary, sorted(frozen['fit'] + frozen['room']))
    write(out / 'dataset_audit/preflight.json', {'native_rgb_size': list(SIZE), 'archive': 'newscan.zip'})
    copy = NativeFrames(out / 'dataset_audit', SIZE)
    digests = {str(i): hashlib.sha256(copy[i]).hexdigest() for i in copy.ids}
    if any(digests[str(i)] != hashlib.sha256(primary[i]).hexdigest() for i in copy.ids):
        raise ValueError('Native Newscan RGB changed in the derived cache')
    write(out / 'rgb_hashes.json', digests)
    with np.load(CALIBRATION) as initial_calibration:
        positions = initial_calibration['positions_m'].copy()
        rotations = initial_calibration['camera_to_world_rotation'].copy()
    for panel in frozen['panels'].values():
        for idx, row in panel['cameras']['fit'].items():
            pose = np.asarray(row['pose'])
            rotations[int(idx)] = pose[:, :3].T
            positions[int(idx)] = -pose[:, :3].T @ pose[:, 3]
    adjusted = out / 'fit_only_poses.npz'
    np.savez_compressed(adjusted, positions_m=positions, camera_to_world_rotation=rotations)
    fuse(out, SOURCE, out / 'geometry', frozen['voxel_m'], adjusted, False)
    with np.load(CALIBRATION) as old_camera, np.load(out / 'geometry/camera_split.npz') as new_camera:
        for key in ('positions_m', 'camera_to_world_rotation', 'intrinsics_native_px'):
            if not np.array_equal(old_camera[key][frozen['room']], new_camera[key][frozen['room']]):
                raise ValueError(f'Booth room calibration changed: {key}')
    write(out / 'preparation.json', {kind: sha(out / file) for kind, file in {
        'roles_sha256': 'input_freeze.json', 'geometry_sha256': 'geometry/metrics.json',
        'calibration_sha256': 'geometry/camera_split.npz', 'rgb_sha256': 'rgb_hashes.json',
    }.items()})


if __name__ == '__main__':
    main()
