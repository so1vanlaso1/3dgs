"""Check source correspondence, MEATS footprint and OLIVER view transfer."""

import cv2
import numpy as np
import torch

from audit_split_or_rescan_stage5_floral_training_views import (
    MATRIX, OUT, archived_models, labeled, read, replay, require, save,
)
from gsplat import rasterization
from iphone_rescan_a05 import render_state
from score_split_or_rescan_stage2 import cer
from screen_split_or_rescan_stage5_panel import rect, transcript


# Centers picked from the unwarped replay-input crops, in OpenCV pixel coordinates.
MARKS = {'MEATS': {'23': {'E/A': [46, 32]}, '180': {'E/A': [45, 31]}},
         'OLIVER': {'257': {'L/I': [43, 41], 'E': [73, 47]},
                    '258': {'L/I': [48, 42], 'E': [87, 48]}}}


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)


def high_pass(image):
    return image - cv2.GaussianBlur(image, (0, 0), 1)


def gap_contrast(image, x, y):
    # At mid-letter height these are the bright flanks on either side of the dark E/A gap.
    return float((image[y-1:y+2, x-6:x-2].mean() + image[y-1:y+2, x+3:x+7].mean()) / 2
                 - image[y-1:y+2, x-1:x+2].mean())


def source_alignment(word, entries):
    rows = []
    for probe, other in (tuple(entries), tuple(reversed(entries))):
        a, b = [gray(cv2.imread(str(OUT / f'{word}_{int(f):05d}_source.png'))) for f in (probe, other)]
        source, dest = (np.float32(entries[f]['projected_fit_quad_crop_xy']) for f in (other, probe))
        h = cv2.getPerspectiveTransform(source, dest)
        warped = high_pass(cv2.warpPerspective(b, h, a.shape[::-1]))
        a = high_pass(a)
        for mark, (x, y) in MARKS[word][probe].items():
            template = a[y-5:y+6, x-7:x+8]
            matches = cv2.matchTemplate(warped[y-9:y+10, x-11:x+12], template, cv2.TM_CCOEFF_NORMED)
            _, maximum, _, (bx, by) = cv2.minMaxLoc(matches)
            rows.append({'reference': int(probe), 'warped_from': int(other), 'mark': mark,
                         'center': [x, y], 'best_shift_px': [bx-4, by-4],
                         'correlation_at_projection': float(matches[4, 4]), 'best_correlation': maximum})
    return rows


def footprint(params, entry, mark, fit_quad):
    pose = np.asarray(entry['view_world_to_camera'])
    k = np.asarray(entry['viewport_intrinsics'])
    metrics = rasterization(*render_state(params), replay.f32(pose)[None], replay.f32(k)[None],
                            *entry['viewport_size'], sh_degree=0, packed=True,
                            near_plane=.05, far_plane=20.)[2]
    keys = ('means2d', 'depths', 'conics', 'gaussian_ids')
    means, depth, conics, ids = (metrics[key].cpu().numpy() for key in keys)
    opacity = params['opacities'].sigmoid().cpu().numpy()[ids]
    x, y = np.asarray(mark) + .5
    offset = np.array([x, y]) - means
    a, b, c = conics.T
    dx, dy = offset.T
    alpha = np.minimum(.999, opacity * np.exp(-.5 * (a*dx*dx + 2*b*dx*dy + c*dy*dy)))
    idx = np.flatnonzero(alpha >= 1/255)
    idx = idx[np.argsort(depth[idx])]
    alpha = alpha[idx]
    weights = alpha * np.cumprod(np.r_[1., 1 - alpha[:-1]]) if len(idx) else alpha
    if not len(idx):
        return {'contributor_count': 0, 'weight_sum': 0}
    fwhm = 2 * np.sqrt(2 * np.log(2)) / np.sqrt(a[idx])
    camera_quad = fit_quad @ pose[:3, :3].T + pose[:3, 3]
    normal = np.linalg.svd(camera_quad - camera_quad.mean(0))[2][-1]
    ray = np.linalg.solve(k, [x, y, 1.])
    plane_depth = float(camera_quad.mean(0) @ normal / (ray @ normal))
    return {'contributor_count': len(idx), 'weight_sum': float(weights.sum()),
            'effective_contributor_count': float(weights.sum()**2 / (weights @ weights)),
            'weighted_horizontal_fwhm_px': float(np.average(fwhm, weights=weights)),
            'weight_fraction_from_fwhm_at_most_3_px': float(weights[fwhm <= 3].sum() / weights.sum()),
            'weighted_mean_center_depth': float(np.average(depth[idx], weights=weights)),
            'fit_plane_depth': plane_depth,
            'weighted_abs_depth_offset_fraction': float(np.average(np.abs(depth[idx] - plane_depth), weights=weights)
                                                        / plane_depth)}


def read_params(path, warm=False):
    state = torch.load(path, map_location='cpu', weights_only=True)
    return {key: val.cuda() for key, val in (state['params'] if warm else state).items()}


def meats_coverage(entries, fit_quad):
    rows = []
    frames = list(map(int, entries))
    for frame, entry in entries.items():
        x, y = MARKS['MEATS'][frame]['E/A']
        tag = f'MEATS_{int(frame):05d}'
        source = gray(cv2.imread(str(OUT / f'{tag}_source.png')))
        for seed in replay.matrix.SEEDS:
            for index, (stage, path, warm) in enumerate(archived_models(seed, 'CA', frames)):
                rendered = gray(cv2.imread(str(OUT / f'{tag}_{seed}_{index}.png')))
                rows.append({'frame': int(frame), 'seed': seed, 'stage': stage, 'xy': [x, y],
                             'source_gap_contrast_luma': gap_contrast(source, x, y),
                             'render_gap_contrast_luma': gap_contrast(rendered, x, y),
                             **footprint(read_params(path, warm), entry, [x, y], fit_quad)})
    return rows


def oliver_transfer(entries, protocol, localized):
    roles = protocol['roles']['OLIVER']
    records = read(MATRIX.parent / 'source_tracks.json')['oliver']
    pose_paths = {str(f): r['cam_from_world'] for f, r in localized['queries'].items()}
    # Fit cameras come from the same sealed COLMAP model used in the replay.
    from pycolmap import Reconstruction
    model = Reconstruction(MATRIX.parent / 'source_map_v2/fit_only/0')
    pose_paths.update({str(int(im.name.split('.')[0])): im.cam_from_world().matrix()
                       for im in model.images.values() if im.has_pose})
    frames = {str(f): role for role, ids in roles.items() for f in ids}
    frames.update({str(f): 'fit' for f in protocol['fit'] if str(f) in records})
    k = np.asarray(localized['intrinsics'])
    origin, scale = np.asarray(protocol['initial_center']), protocol['fit_scene_scale']
    focus = np.asarray(protocol['target_geometry']['OLIVER']).mean(0)
    def pose(frame):
        raw = np.asarray(pose_paths[frame])
        return np.vstack((np.column_stack((raw[:, :3], scale*(raw[:, :3] @ origin + raw[:, 3]))), [0, 0, 0, 1]))
    def direction(frame):
        p = pose(frame)
        u = -p[:3, :3].T @ p[:3, 3] - focus
        return u / np.linalg.norm(u)
    nearest = lambda f: min(float(np.degrees(np.arccos(np.clip(direction(f) @ direction(g), -1, 1))))
                            for g in entries)
    dims = tuple(localized['targets']['oliver']['crop_size'])
    panels, rows = [], []
    cases = [list(archived_models(seed, 'AC', roles['targeted'])) for seed in replay.matrix.SEEDS]
    checkpoints = [(seed, stage, read_params(path, warm))
                   for seed, case in zip(replay.matrix.SEEDS, cases, strict=True) for stage, path, warm in case[1:]]
    for frame in sorted(frames, key=lambda f: (nearest(f), int(f))):
        source = cv2.imread(str(MATRIX.parent / 'source_map_v2/undistorted' / f'{int(frame):05d}.png'))
        quad = np.float32(records[frame]['quad'])
        h = cv2.getPerspectiveTransform(quad, rect((0, 0, dims[0]-1, dims[1]-1)))
        reference = cv2.warpPerspective(cv2.cvtColor(source, cv2.COLOR_BGR2GRAY), h, dims)
        ref_hp = high_pass(reference.astype(np.float32))[8:-8, 12:-12]
        angle = nearest(frame)
        source_ocr = transcript(reference, False)
        column = [labeled(cv2.cvtColor(reference, cv2.COLOR_GRAY2BGR),
                          f'{frame} {frames[frame]} {angle:.1f} deg', 1)]
        for seed, stage, params in checkpoints:
            rgb = replay.render(params, replay.f32(pose(frame)), replay.f32(k), (960, 540))[0]
            rgb = rgb[0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
            patch = cv2.warpPerspective(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), h, dims)
            hp = high_pass(patch.astype(np.float32))[8:-8, 12:-12]
            pred = transcript(patch, False)
            rows.append({'frame': int(frame), 'role': frames[frame], 'seed': seed, 'stage': stage,
                         'angle_to_nearest_targeted_deg': angle, 'source_ocr': source_ocr,
                         'native_word_quad_width_px': records[frame]['width_px'],
                         'render_ocr': pred, 'cer': cer(pred, 'OLIVER'), 'exact': pred == 'OLIVER',
                         'stroke_band_correlation': float(cv2.matchTemplate(hp, ref_hp, cv2.TM_CCOEFF_NORMED)[0, 0]),
                         'score_pose_calibration': 'sealed full-frame'})
            if seed == 43:
                column.append(labeled(cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR), f'{seed} {stage}', 1))
        if frames[frame] != 'fit':
            panels.append(np.hstack(column))
    save('OLIVER_view_transfer.png', np.vstack(panels))
    return rows


@torch.inference_mode()
def main():
    cv2.setNumThreads(2)
    data = read(OUT / 'training_views.json')
    protocol = read(MATRIX / 'protocol.json')
    localized = read(MATRIX.parent / 'source_map_v2/withheld_localization.json')
    alignment = {word: source_alignment(word, entries) for word, entries in data.items()}
    print(alignment, flush=True)
    coverage = meats_coverage(data['MEATS'], np.asarray(protocol['target_geometry']['MEATS']))
    print('MEATS coverage measured', flush=True)
    transfer = oliver_transfer(data['OLIVER'], protocol, localized)
    require(len(coverage) == 24 and sum(r['role'] == 'score' for r in transfer) == 18, 'Incomplete audit')
    replay.write(OUT / 'branch_diagnostics.json', {
        'source_alignment': alignment, 'meats_gap_coverage': coverage, 'oliver_view_transfer': transfer,
        'footprint_method': 'Single-pixel projected conic, center-depth alpha compositing approximation.',
    })


if __name__ == '__main__':
    main()
