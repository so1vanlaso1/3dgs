"""Measure Bookstores predictor features strictly from initial-fit frames."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

import measure_split_or_rescan_stage5_features as features
from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_stage5_matrix import SEEDS, require
from screen_split_or_rescan_stage5_dl3dv import DATA, NS, SIZE, load_camera_model, source_image


# Pixel corners on strictly initial-fit undistorted frames (zero close/heldout input).
ANNOTATIONS = {
    'coins': {
        44: [[149, 283], [195, 280], [199, 293], [153, 297]],
        46: [[118, 285], [164, 282], [169, 294], [123, 299]],
        246: [[148, 179], [204, 185], [204, 202], [147, 197]],
        247: [[167, 182], [223, 187], [222, 205], [166, 200]],
        248: [[183, 183], [236, 188], [235, 205], [182, 200]],
        251: [[232, 186], [280, 190], [280, 206], [231, 202]],
    },
    'house': {
        68: [[564, 147], [593, 147], [592, 156], [563, 155]],
        72: [[552, 137], [582, 138], [581, 147], [551, 146]],
        73: [[545, 137], [576, 138], [575, 147], [544, 146]],
        74: [[539, 135], [570, 136], [569, 145], [538, 144]],
        75: [[538, 134], [569, 136], [568, 145], [537, 143]],
        76: [[537, 134], [568, 135], [567, 144], [536, 143]],
    },
}


def triangulate(pose, k, observations):
    design = []
    for frame, pixels in observations.items():
        camera = k @ pose[frame][:3]
        design.append(np.asarray(pixels, dtype=np.float64)[..., None] * camera[2] - camera[:2])
    equations = np.asarray(design).transpose(1, 0, 2, 3).reshape(4, -1, 4)
    world = np.linalg.svd(equations)[2][:, -1]
    quad = world[:, :3] / world[:, 3:]
    errors = {}
    for frame, pixels in observations.items():
        uv, depth = project(quad, pose[frame][:3], k)
        require(np.all(depth > 0), f'Fit-only plane is behind frame {frame}')
        errors[frame] = float(np.median(np.linalg.norm(uv - pixels, axis=1)))
    require(max(errors.values()) <= 3.0, f'Fit-only marking fails reprojection: {errors}')
    return quad, errors


def run(matrix_dir, output):
    protocol = read(matrix_dir / 'protocol.json')
    fit = set(protocol['fit'])
    frames = {frame for observations in ANNOTATIONS.values() for frame in observations}
    package = {frame for panel in protocol['roles'].values() for ids in panel.values() for frame in ids}
    require(frames <= fit and not frames & (package | set(protocol['room'])), 'Unsafe feature input roles')
    require(sha(DATA / 'video_timestamps.json') == protocol['video_timestamps_sha256'], 'Changed timestamps')
    require(sha(NS / 'transforms.json') == protocol['transforms_sha256'], 'Changed transforms')

    k, map1, map2, poses3, _, _ = load_camera_model()
    pose = {frame: np.vstack((poses3[frame], [0.0, 0.0, 0.0, 1.0])) for frame in frames}
    opencv_k = k.copy()
    opencv_k[:2, 2] -= 0.5
    rgb = {
        frame: cv2.cvtColor(cv2.remap(cv2.imread(str(source_image(frame))), map1, map2, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        for frame in frames
    }
    inputs = {
        str(path): sha(path)
        for path in [
            DATA / 'video_timestamps.json',
            NS / 'transforms.json',
            matrix_dir / 'protocol.json',
            *[source_image(frame) for frame in sorted(frames)],
            *sorted((NS / 'colmap/sparse/0').glob('*.bin')),
        ]
    }
    geometry = {side: triangulate(pose, opencv_k, observations) for side, observations in ANNOTATIONS.items()}
    result = []
    for seed in SEEDS:
        folder = matrix_dir / f'seed{seed}'
        state = folder / 'state.pt'
        state_hash = sha(state)
        require(state_hash == read(folder / 'warm.json')['checkpoint_sha256'], f'Changed {state}')
        inputs[str(state)] = state_hash
        checkpoint = torch.load(state, map_location='cpu', weights_only=True)
        params = {key: tensor.cuda() for key, tensor in checkpoint['params'].items()}
        for side, observations in ANNOTATIONS.items():
            started = perf_counter()
            quad, errors = geometry[side]
            records, widths, directions = [], [], []
            for frame, pixels in observations.items():
                pixels = np.asarray(pixels, dtype=np.float64)
                measured = features.measure_view(params, pose[frame], k, rgb[frame], pixels, None, quad)
                if measured is not None:
                    records.append({'frame': frame, **measured})
                widths.append(np.mean(np.linalg.norm(pixels[[1, 2]] - pixels[[0, 3]], axis=1)))
                view = pose[frame][:3]
                ray = -view[:, :3].T @ view[:, 3] - quad.mean(axis=0)
                ray /= np.linalg.norm(ray)
                if all(ray @ other < np.cos(np.deg2rad(10)) for other in directions):
                    directions.append(ray)
            result.append({
                'recipe': 'matched', 'session': 'bookstore', 'artifact': side, 'seed': seed,
                'roi': 'initial_fit_manual', 'checkpoint_sha256': state_hash,
                'best_width_fraction': float(max(widths) / SIZE[0]), 'visible_directions': len(directions),
                'fit_reprojection_median_px': errors, 'quad_world': quad.tolist(), 'per_view': records,
                'initial_rgb_sha256': {frame: inputs[str(source_image(frame))] for frame in observations},
                **{name: features.avg(records, name) for name in
                   ('stroke_px', 'sharpness', 'footprint_over_stroke', 'large_weight_share', 'residual',
                    'foreground_weight_share')},
                'feature_seconds': perf_counter() - started,
            })
    write(output, {
        'features': result, 'input_sha256': inputs, 'extractor_sha256': sha(Path(__file__)),
        'measurement_sha256': sha(Path(features.__file__)),
    })


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(args.matrix, args.output)
