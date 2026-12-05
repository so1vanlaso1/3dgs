"""Measure Patio predictor features from manually marked initial-fit frames."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pycolmap
import torch

import measure_split_or_rescan_stage5_features as features
from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_stage5_matrix import SEEDS, require
from screen_split_or_rescan_stage5_courtyard import DATA, SIZE, source_image


# Pixel corners marked directly on initial-fit RGB at native resolution.
# The archive homographies and photo/score crops are separate inputs to the replay.
ANNOTATIONS = {
    'visit_map': {
        1148: [[372, 140], [397, 146], [395, 155], [371, 149]],
        1156: [[370, 132], [398, 138], [396, 147], [369, 141]],
        1160: [[367, 125], [398, 132], [396, 144], [366, 136]],
        1164: [[364, 123], [397, 131], [395, 140], [363, 133]],
        1168: [[353, 112], [386, 120], [383, 131], [352, 123]],
        1172: [[325, 97], [360, 105], [357, 116], [324, 107]],
    },
    'movers': {
        1156: [[675, 179], [714, 178], [714, 189], [675, 189]],
        1160: [[688, 177], [728, 176], [728, 185], [688, 186]],
        1164: [[699, 173], [742, 172], [742, 183], [699, 184]],
        1168: [[700, 168], [744, 167], [743, 178], [700, 179]],
        1172: [[681, 163], [723, 162], [723, 173], [681, 173]],
    },
}


def triangulate(pose, k, observations):
    design = []
    for frame, pixels in observations.items():
        camera = k @ pose[frame][:3]
        design.append(np.asarray(pixels)[..., None] * camera[2] - camera[:2])
    equations = np.asarray(design).transpose(1, 0, 2, 3).reshape(4, -1, 4)
    world = np.linalg.svd(equations)[2][:, -1]
    quad = world[:, :3] / world[:, 3:]
    errors = {}
    for frame, pixels in observations.items():
        uv, depth = project(quad, pose[frame][:3], k)
        require(np.all(depth > 0), f'Fit-only plane is behind frame {frame}')
        errors[frame] = float(np.median(np.linalg.norm(uv - pixels, axis=1)))
    require(max(errors.values()) <= 3., f'Fit-only marking fails reprojection: {errors}')
    return quad, errors


def run(matrix, output):
    protocol = read(matrix / 'protocol.json')
    fit = set(protocol['fit'])
    frames = {frame for observations in ANNOTATIONS.values() for frame in observations}
    package = {frame for panel in protocol['roles'].values() for ids in panel.values() for frame in ids}
    require(frames <= fit and not frames & (package | set(protocol['room'])), 'Unsafe feature input roles')
    manifest_path = DATA / 'capture_manifest.json'
    require(sha(manifest_path) == protocol['manifest_sha256'], 'Changed Patio archive')
    manifest = read(manifest_path)['frames']
    recon = pycolmap.Reconstruction(str(DATA / 'sparse'))
    cameras = {image.name: image for image in recon.images.values()}
    pose = {frame: np.vstack((cameras[manifest[frame]['name']].cam_from_world().matrix(), [0, 0, 0, 1]))
            for frame in frames}
    k = recon.cameras[next(iter(recon.images.values())).camera_id].calibration_matrix()
    opencv_k = k.copy()
    opencv_k[:2, 2] -= .5
    rgb = {frame: cv2.cvtColor(cv2.imread(str(source_image(frame))), cv2.COLOR_BGR2RGB) for frame in frames}
    inputs = {str(path): sha(path) for path in [manifest_path, matrix / 'protocol.json',
              *[source_image(frame) for frame in sorted(frames)], *sorted((DATA / 'sparse').glob('*.bin'))]}
    geometry = {side: triangulate(pose, opencv_k, observations) for side, observations in ANNOTATIONS.items()}
    result = []
    for seed in SEEDS:
        folder = matrix / f'seed{seed}'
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
                pixels = np.asarray(pixels)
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
                'recipe': 'matched', 'session': 'courtyard', 'artifact': side, 'seed': seed,
                'roi': 'initial_fit_manual', 'checkpoint_sha256': state_hash,
                'best_width_fraction': float(max(widths) / SIZE[0]), 'visible_directions': len(directions),
                'fit_reprojection_median_px': errors, 'quad_world': quad.tolist(), 'per_view': records,
                'initial_rgb_sha256': {frame: inputs[str(source_image(frame))] for frame in observations},
                **{name: features.avg(records, name) for name in
                   ('stroke_px', 'sharpness', 'footprint_over_stroke', 'large_weight_share', 'residual',
                    'foreground_weight_share')},
                'feature_seconds': perf_counter() - started,
            })
    write(output, {'features': result, 'input_sha256': inputs, 'extractor_sha256': sha(Path(__file__)),
                   'measurement_sha256': sha(Path(features.__file__))})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(args.matrix, args.output)
