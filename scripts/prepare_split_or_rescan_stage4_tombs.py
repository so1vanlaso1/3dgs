"""Build a fit-only room baseline input for the archived Ancient Tombs panel."""

import argparse
import csv
from pathlib import Path
import time
from zipfile import ZipFile

import cv2
import numpy as np

from audit_split_or_rescan_stage4_archive import ANCHOR, ANSWER, BODY, PANEL, ROOT as SCREEN, TITLE, held_out_flow, to_native
from iphone_rescan_alignment import NativeFrames
from register_split_or_rescan_stage2 import camera, on_plane, project, read, sha, view, write
from score_split_or_rescan_stage2 import ocr
from stray_quality_cache import build_cache
from stray_quality_fusion import fuse


OUTPUT = SCREEN.parent.parent / 'stage4_tombs_candidate_20261130'
SIZE = (1920, 1440)
PHOTO_IDS = {'wide': (6180, 6225), 'targeted': (6680, 6780), 'score': (7800, 7980)}
ROOM_WITHHELD = (1820, 1826, 1832, 1888, 1894, 1900, 1950, 1956, 1962)
FIT_OPTIONS = tuple(i for i in range(1800, 1993, 4) if min(abs(i - frame) for frame in ROOM_WITHHELD) > 5)


def records(source):
    with source.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    return {int(row['frame']): {'intrinsics_native_px': {key: float(row[key]) for key in ('fx', 'fy', 'cx', 'cy')},
                               'recorded_pose': {'position_m': [float(row[key]) for key in ('x', 'y', 'z')],
                                                 'quaternion_xyzw': [float(row[key]) for key in ('qx', 'qy', 'qz', 'qw')]}}
            for row in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    begin = time.perf_counter()
    cv2.setNumThreads(2)
    prepared = SCREEN / 'metric_flow_expanded'
    calibration = read(prepared / 'metric_screen.json')
    with (prepared / 'screen.csv').open(encoding='utf-8', newline='') as stream:
        qualified = {int(row['frame']): row for row in csv.DictReader(stream) if row['status'].startswith('candidate passes')}
    auxiliary = {frame for frames in PHOTO_IDS.values() for frame in frames}
    if not auxiliary.issubset(qualified):
        raise ValueError('Proposed photo and reference role frames require a complete local pose screen')
    if not set(FIT_OPTIONS).isdisjoint(set(ROOM_WITHHELD) | auxiliary):
        raise ValueError('Fit and external roles overlap')
    center = np.asarray(calibration['plane_center_world'])
    normal = np.asarray(calibration['plane_normal_world'])
    source = out / 'source'
    source.mkdir()
    odometry = SCREEN.parent.parent / 'archive_revisit_20261130/fadddc42db/odometry.csv'
    data = records(odometry)
    (source / 'odometry.csv').write_bytes(odometry.read_bytes())
    audit = out / 'dataset_audit'
    split_dir = out / 'splits'
    audit.mkdir()
    split_dir.mkdir()
    write(audit / 'preflight.json', {'native_rgb_size': SIZE, 'archive': 'mo.zip', 'capture_id': 'fadddc42db'})
    write(split_dir / 'frame_split.json', {'fit': FIT_OPTIONS, 'heldout': ROOM_WITHHELD,
                                          'withheld': sorted(set(ROOM_WITHHELD) | auxiliary)})
    build_cache(out, SCREEN)
    images = NativeFrames(audit, SIZE)
    anchor = cv2.imread(str(SCREEN / 'metric_pose_screen' / f'{ANCHOR:06}.png'), cv2.IMREAD_GRAYSCALE)
    anchor_pose, anchor_k = view(data[ANCHOR]), camera(data[ANCHOR])
    polygon, title, body = map(to_native, (PANEL, TITLE, BODY))
    panel_world = on_plane(polygon, anchor_pose, anchor_k, center, normal)
    title_world = on_plane(title, anchor_pose, anchor_k, center, normal)
    crop_destination = np.float32([[0, 0], [619, 0], [619, 74], [0, 74]])
    crop_dir = out / 'source_title'
    masks = out / 'fit_masks'
    crop_dir.mkdir()
    masks.mkdir()
    views = np.asarray([view(row) for row in data.values()])
    fit_frames, ledger = [], []
    for frame in sorted(set(FIT_OPTIONS) | set(ROOM_WITHHELD)):
        rgb = np.asarray(images[frame])
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        k, current = camera(data[frame]), views[frame]
        flow = held_out_flow(anchor, polygon, title, body, gray, k, current, center, normal, anchor_pose, anchor_k)
        role = 'fit' if frame in FIT_OPTIONS else 'room_holdout'
        row = {'frame': frame, 'role': role, 'flow_fit': 0, 'flow_check': 0, 'check_median_px': '',
               'check_p90_px': '', 'exact_title': '', 'output_pose': 'recorded room view'}
        if flow is not None:
            pose, signal, _, _, points = flow
            if signal:
                row.update(flow_fit=points, flow_check=signal['count'], check_median_px=signal['median'],
                           check_p90_px=signal['p90'])
            if signal and signal['count'] >= 10 and signal['median'] <= 2.5 and signal['p90'] <= 5.:
                box, z = project(title_world, pose, k)
                in_frame = (z > .05).all() and (box >= 0).all() and (box < np.asarray(SIZE) - 1).all()
                if in_frame:
                    rectified = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(box.astype(np.float32), crop_destination), (620, 75))
                    raw = ocr(rectified)
                    row.update(exact_title=int(raw == ANSWER), output_pose='local calibrated plane')
                    views[frame] = pose
                    cv2.imwrite(str(crop_dir / f'{frame:06}.png'), rectified)
                    if role == 'fit':
                        points, _ = project(panel_world, pose, k)
                        mask = np.zeros(SIZE[::-1], np.uint8)
                        cv2.fillConvexPoly(mask, np.rint(points).astype(np.int32), 255)
                        cv2.imwrite(str(masks / f'{frame:06}.png'), mask)
                        fit_frames.append(frame)
        ledger.append(row)
    with (out / 'fit_pose_ledger.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)
    fit_readable = [row['frame'] for row in ledger if row['role'] == 'fit' and row['exact_title'] == 1]
    if len(fit_frames) < 10 or len(fit_readable) < 3:
        write(out / 'gate.json', {'passed': False, 'reason': 'too few independently checked fit poses or readable fit views',
                                 'candidate_fit_views': len(FIT_OPTIONS), 'qualified_fit_views': fit_frames,
                                 'exact_fit_title': fit_readable, 'wall_seconds': time.perf_counter() - begin})
        print(f'Tombs fit-input gate held: {len(fit_frames)} qualified poses, {len(fit_readable)} readable title crops.')
        return
    write(split_dir / 'frame_split.json', {'fit': fit_frames, 'heldout': ROOM_WITHHELD,
                                          'withheld': sorted(set(ROOM_WITHHELD) | auxiliary)})
    del images
    build_cache(out, SCREEN)
    for folder in ('depth', 'confidence'):
        (source / folder).mkdir()
    with ZipFile('mo.zip') as archive:
        for frame in sorted(set(fit_frames) | set(ROOM_WITHHELD)):
            for folder in ('depth', 'confidence'):
                name = f'{frame:06}.png'
                (source / folder / name).write_bytes(archive.read(f'fadddc42db/{folder}/{name}'))
    rotations = views[:, :3, :3].transpose(0, 2, 1)
    positions = -(rotations @ views[:, :3, 3, None])[..., 0]
    rigid = out / 'corrected_fit_poses.npz'
    np.savez_compressed(rigid, positions_m=positions, camera_to_world_rotation=rotations)
    fuse(out, source, out / 'geometry', .012, rigid, False)
    write(out / 'gate.json', {'passed': True, 'status': 'archive fit inputs verified; weak-render criterion pending',
                             'qualified_fit_frames': fit_frames, 'exact_fit_title': fit_readable, 'room_holdout': ROOM_WITHHELD,
                             'auxiliary_ids': PHOTO_IDS, 'panel_world': panel_world.tolist(), 'title_world': title_world.tolist(),
                             'title_answer': ANSWER, 'fit_mask_count': len(fit_frames), 'source_metric_audit_sha256': sha(prepared / 'metric_screen.json'),
                             'geometry_metrics_sha256': sha(out / 'geometry/metrics.json'), 'room_scope': 'first panel vicinity in the archive',
                             'wall_seconds': time.perf_counter() - begin})
    print(f'Tombs fit inputs frozen: {len(fit_frames)} checked fit views, {len(fit_readable)} exact title crops, 9 room views.')


if __name__ == '__main__':
    main()
