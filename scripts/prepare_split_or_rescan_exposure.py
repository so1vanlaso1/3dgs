"""Build a denser fit from the joint-gallery archive without changing the score views."""

import argparse
import shutil
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from prepare_split_or_rescan_joint import OUTPUT as SOURCE, SCREEN, SIZE
from register_split_or_rescan_stage2 import read, sha, write
from stray_quality_cache import build_cache
from stray_quality_fusion import fuse


OUTPUT = SOURCE.with_name('stage4_gallery_exposure_20261130')
STRIDE = 30
SCORE_MARGIN = 25
VOXEL = .018


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'preparation.json').exists():
        raise FileExistsError(f'Gallery fit has already been frozen in {out}')
    start = time.perf_counter()
    setup = read(SOURCE / 'preparation.json')
    old_split = read(SOURCE / 'splits/frame_split.json')
    fit, room, withheld = [set(old_split[key]) for key in ('fit', 'heldout', 'withheld')]
    corrected = SOURCE / 'corrected_fit_poses.npz'
    with np.load(SOURCE / 'geometry/camera_split.npz') as previous:
        positions = previous['positions_m']
        previous_room_calibration = {key: previous[key][old_split['heldout']] for key in
                                     ('positions_m', 'camera_to_world_rotation', 'intrinsics_native_px', 'timestamps_s')}
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    # Ignore offsets introduced by the already-qualified panel pose overrides.
    panel_fit = set(sum([panel['fit'] for panel in setup['panels'].values()], []))
    jumps = [i for i in (np.flatnonzero(steps >= .10) + 1).tolist() if i not in panel_fit and i - 1 not in panel_fit]
    excluded_score = {f for ref in room for f in range(ref - SCORE_MARGIN, ref + SCORE_MARGIN + 1)}
    excluded_tracking = {f for jump in jumps for f in range(jump - 6, jump + 7)}
    added = set(range(100, len(positions) - 150, STRIDE)) - (fit | withheld | excluded_score | excluded_tracking)
    split = {'fit': sorted(fit | added), 'heldout': sorted(room), 'withheld': sorted(withheld)}
    if len(added) < 3 * len(fit) or (fit | added) & withheld:
        raise ValueError('The denser fit has insufficient disjoint RGB-D frames')
    for directory in ('dataset_audit', 'splits', 'source/depth', 'source/confidence'):
        (out / directory).mkdir(parents=True, exist_ok=True)
    write(out / 'splits/frame_split.json', split)
    write(out / 'fit_freeze.json', {'source_preparation_sha256': sha(SOURCE / 'preparation.json'),
                                   'source_split_sha256': sha(SOURCE / 'splits/frame_split.json'),
                                   'source_camera_sha256': sha(SOURCE / 'geometry/camera_split.npz'),
                                   'pose_sha256': sha(corrected), 'retained_fit': sorted(fit), 'added_fit': sorted(added),
                                   'sample_stride_frames': STRIDE, 'new_fit_room_margin_frames': SCORE_MARGIN,
                                   'tracking_jump_m': .10, 'tracking_jump_frames': jumps, 'tracking_margin_frames': 6,
                                   'voxel_m': VOXEL})
    write(out / 'dataset_audit/preflight.json', {'native_rgb_size': SIZE, 'archive': 'mo.zip',
                                                'capture_id': setup['capture_id']})
    source = out / 'source'
    shutil.copyfile(SOURCE / 'source/odometry.csv', source / 'odometry.csv')
    build_cache(out, SCREEN)
    with ZipFile('mo.zip') as archive:
        for frame in split['fit'] + split['heldout']:
            for folder in ('depth', 'confidence'):
                name = f'{frame:06}.png'
                (source / folder / name).write_bytes(archive.read(f"{setup['capture_id']}/{folder}/{name}"))
    fuse(out, source, out / 'geometry', VOXEL, corrected, False)
    with np.load(out / 'geometry/camera_split.npz') as new:
        for key, values in previous_room_calibration.items():
            if not np.array_equal(new[key][old_split['heldout']], values):
                raise ValueError(f'Frozen score camera calibration changed for {key}')
    write(out / 'preparation.json', {**setup, 'fit': split['fit'], 'gallery_fit': sorted(set(setup['gallery_fit']) | added),
                                     'retained_original_fit': sorted(fit), 'added_gallery_fit': sorted(added),
                                     'geometry_metrics_sha256': sha(out / 'geometry/metrics.json'),
                                     'camera_split_sha256': sha(out / 'geometry/camera_split.npz'),
                                     'fit_freeze_sha256': sha(out / 'fit_freeze.json'),
                                     'preparation_wall_seconds': time.perf_counter() - start})


if __name__ == '__main__':
    main()
