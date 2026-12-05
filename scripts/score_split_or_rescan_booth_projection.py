"""Project the frozen booth RGB onto its calibrated text planes and score the held-out crops."""

import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from register_split_or_rescan_stage2 import on_plane, project, read, sha, transform, write
from run_split_or_rescan_stage3 import csv_rows, load_png
from score_split_or_rescan_stage2 import centered_crop, ocr
from score_split_or_rescan_stage3 import crop_score, image


ROOT = Path('results/split_or_rescan')
BOOTH = ROOT / 'stage4_booth_joint_20261130'
TIGHT = ROOT / 'stage4_booth_text_freeze_20261130'
OUTPUT = ROOT / 'stage4_booth_plane_projection_20261130'
ALIGNMENT_RADIUS = 8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def corners(size):
    w, h = np.asarray(size) - 1
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=float)


def camera_plane_matrix(camera, center, basis):
    pose, k = np.asarray(camera['pose']), np.asarray(camera['k_opencv'])
    rotation, translation = pose[:, :3], pose[:, 3]
    return k @ np.column_stack((rotation @ basis, rotation @ center + translation))


def geometry(source, target, center, basis, normal, crop_h, size, target_size):
    source_matrix = camera_plane_matrix(source, center, basis)
    target_matrix = camera_plane_matrix(target, center, basis)
    homography = target_matrix @ np.linalg.inv(source_matrix)

    # Verify the mapping using an independent held-out ray/plane intersection.
    crop_corners = corners(size)
    crop_probes = np.vstack((crop_corners, crop_corners.mean(axis=0)))
    target_pixels = transform(crop_probes, np.linalg.inv(crop_h))
    require(((target_pixels >= 0) & (target_pixels <= np.asarray(target_size) - 1)).all(),
            'Frozen crop goes outside the held-out sensor')
    world = on_plane(target_pixels, np.asarray(target['pose']), np.asarray(target['k_opencv']), center, normal)
    sensor_points = []
    for cam in (source, target):
        pixels, depth = project(world, np.asarray(cam['pose']), np.asarray(cam['k_opencv']))
        require((depth > .05).all(), 'Frozen text plane goes behind a camera')
        sensor_points.append(pixels)
    source_pixels, target_check = sensor_points
    error = max(abs(target_check - target_pixels).max(),
                abs(transform(source_pixels, homography) - target_pixels).max())
    require(error < 1e-6, 'Plane homography disagrees with ray/plane projection')
    return homography, target_pixels[:4], source_pixels[:4], float(error)


def warp_crop(gray, homography, crop_h, size, target_pixels, native):
    support = np.ones(gray.shape, np.float32)
    if not native:
        mapping = crop_h @ homography
        return centered_crop(gray, mapping, size), centered_crop(support, mapping, size) >= 1 - 1e-6

    # Render an integer-aligned ROI of the destination's native pixel grid.
    # A halo covers all bilinear neighbors when the frozen rectification is applied.
    x0, y0 = np.floor(target_pixels.min(axis=0)).astype(int) - 2
    x1, y1 = np.ceil(target_pixels.max(axis=0)).astype(int) + 3
    shift = np.array([[1., 0., -x0], [0., 1., -y0], [0., 0., 1.]])
    roi_size = (int(x1 - x0), int(y1 - y0))
    raster = centered_crop(gray, shift @ homography, roi_size)
    raster_support = centered_crop(support, shift @ homography, roi_size)
    roi_to_crop = crop_h @ np.linalg.inv(shift)
    return (centered_crop(raster, roi_to_crop, size),
            centered_crop(raster_support, roi_to_crop, size) >= 1 - 1e-6)


def alignment(observed, reference):
    # Post-score diagnostic only. Compare the same interior pixels of the reference
    # at every candidate offset, using high-pass luminance to reduce exposure effects.
    radius = ALIGNMENT_RADIUS
    a, b = observed.astype(np.float32), reference.astype(np.float32)
    a -= cv2.GaussianBlur(a, (0, 0), 2)
    b -= cv2.GaussianBlur(b, (0, 0), 2)
    correlations = cv2.matchTemplate(a, b[radius:-radius, radius:-radius], cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(correlations)
    dx, dy = x - radius, y - radius
    return {'highpass_corr_at_zero': float(correlations[radius, radius]), 'highpass_corr_peak': peak,
            'observed_offset_x_px': dx, 'observed_offset_y_px': dy,
            'offset_on_search_boundary': int(max(abs(dx), abs(dy)) == radius)}


def run_projection(out):
    frozen_path = BOOTH / 'input_freeze.json'
    old_protocol = read(TIGHT / 'protocol.json')
    require(sha(frozen_path) == old_protocol['input_sha256'], 'Changed booth input freeze')
    frozen = read(frozen_path)
    used_inputs = {str(frozen_path): sha(frozen_path), str(TIGHT / 'protocol.json'): sha(TIGHT / 'protocol.json')}
    panel_planes, rows, references, identity_checks = {}, [], {}, []

    def load(path, digest, mode):
        used_inputs[path] = digest
        return load_png(path, digest, mode)

    for side, panel in frozen['panels'].items():
        quads = np.asarray(list(panel['quads_world'].values())).reshape(-1, 3)
        center = quads.mean(axis=0)
        _, _, basis = np.linalg.svd(quads - center, full_matrices=False)
        normal = basis[2]
        plane_error = float(abs((quads - center) @ normal).max())
        require(plane_error < 1e-8, f'Frozen {side} quadrilaterals do not share a plane')
        panel_planes[side] = {'center_m': center.tolist(), 'normal': normal.tolist(),
                              'max_frozen_corner_distance_m': plane_error}

        roles, cameras = panel['roles'], panel['cameras']
        require(set(roles['score']).isdisjoint(roles['fit']) and not set(roles['score']) & set(frozen['fit']),
                f'Held-out {side} frames overlap with Newscan fitting')
        sources = [('targeted', idx) for idx in roles['targeted']] + [('fit_anchor', panel['anchor'])]
        source_images = []
        for role, idx in sources:
            cam = cameras['targeted' if role == 'targeted' else 'fit'][str(idx)]
            gray = cv2.cvtColor(load(cam['image'], cam['rgb_sha256'], cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
            source_images.append((role, idx, cam, gray))
        for idx in roles['score']:
            target = cameras['score'][str(idx)]
            target_gray = cv2.cvtColor(load(target['image'], target['rgb_sha256'], cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
            target_size = target_gray.shape[::-1]
            for kind, ref in target['crops'].items():
                reference = load(ref['crop'], ref['reference_crop_sha256'], cv2.IMREAD_GRAYSCALE)
                crop_h, size = np.asarray(ref['crop_homography_native']), tuple(ref['dimensions_px'])
                require(np.array_equal(centered_crop(target_gray, crop_h, size), reference), 'Frozen crop changed')
                require(ocr(reference) == ref['answer'], 'Held-out OCR reference changed')
                references[side, idx, kind] = reference

                plane_args = (center, basis[:2].T, normal, crop_h, size, target_size)
                identity, target_pixels, _, _ = geometry(target, target, *plane_args)
                same, support = warp_crop(target_gray, identity, crop_h, size, target_pixels, native=True)
                # OpenCV's integer ROI origin can change bilinear rounding at ties.
                # Both code paths must recreate the frozen reference at OCR and pixel scale.
                delta = np.abs(same.astype(float) - reference)
                require(support.all() and float(delta.mean()) < .03 and ocr(same) == ref['answer'],
                        f'Native self-projection changed {side}/{idx}/{kind}')
                identity_checks.append({'side': side, 'frame': idx, 'text': kind, 'ocr_exact': 1,
                                        'mae_8bit': float(delta.mean()), 'max_delta_8bit': int(delta.max())})

                for role, source_id, source, gray in source_images:
                    h, target_pixels, source_pixels, geometry_error = geometry(source, target, *plane_args)
                    for mode in ('native', 'single_warp'):
                        prefix = f'{side}_{kind}_heldout{idx}_{role}{source_id}_{mode}'
                        path = out / 'crops' / f'{prefix}.png'
                        mask_path = out / 'crops' / f'{prefix}_support.png'
                        patch, support = warp_crop(gray, h, crop_h, size, target_pixels, native=mode == 'native')
                        image(path, patch)
                        image(mask_path, support.astype(np.uint8) * 255)
                        complete = bool(support.all())
                        scores = {field: None for field in ('ocr_raw', 'ocr_exact', 'cer', 'psnr_db', 'ssim',
                                                           'stroke_edge_error', 'exact_edge_f1')}
                        offsets = {field: None for field in ('highpass_corr_at_zero', 'highpass_corr_peak',
                                                            'observed_offset_x_px', 'observed_offset_y_px',
                                                            'offset_on_search_boundary')}
                        if complete:
                            scores = crop_score(path, reference, support, ref['answer'])
                            offsets = alignment(patch, reference)
                        scores['render_sha256'] = sha(path)
                        scores['valid_pixels'] = int(support.sum())
                        scores['failure_reason'] = '' if complete else 'crop extends outside source sensor'
                        rows.append({'side': side, 'frame': idx, 'text': kind, 'answer': ref['answer'], 'source_role': role,
                                     'source_frame': source_id, 'mode': mode, 'full_coverage': int(complete),
                                     'coverage_fraction': float(support.mean()), 'scored_crop': path.relative_to(out).as_posix(),
                                     'support_mask': mask_path.relative_to(out).as_posix(), 'support_sha256': sha(mask_path),
                                     'reference_sha256': ref['reference_crop_sha256'],
                                     'source_top_edge_px': float(np.linalg.norm(source_pixels[1] - source_pixels[0])),
                                     'target_top_edge_px': float(np.linalg.norm(target_pixels[1] - target_pixels[0])),
                                     'ray_projection_max_error_px': geometry_error, **scores, **offsets})
    return rows, references, identity_checks, used_inputs, panel_planes


def comparison_images(out, rows, references):
    for side, kind in sorted({(s, k) for s, _, k in references}):
        panels = [(idx, ref) for (s, idx, k), ref in references.items() if (s, k) == (side, kind)]
        width, height = panels[0][1].shape[::-1]
        sheet = Image.new('RGB', (2 * width + 40, len(panels) * (4 * (2 * height + 23) + 36) + 36), '#f3f5f8')
        draw = ImageDraw.Draw(sheet)
        draw.text((20, 14), f'{side.title()} booth {"body line" if kind == "line" else "heading"} | Native camera projections', fill='#182231')
        y = 44
        for idx, ref in panels:
            draw.text((20, y), f'Newscan {idx} reference | {ocr(ref)}', fill='#182231')
            y += 19
            sheet.paste(Image.fromarray(ref).resize((2 * width, 2 * height), Image.Resampling.NEAREST), (20, y))
            y += 2 * height + 4
            for row in (r for r in rows if (r['side'], r['frame'], r['text'], r['mode']) == (side, idx, kind, 'native')):
                label = 'Revisit' if row['source_role'] == 'targeted' else 'Newscan fit anchor'
                detail = row['ocr_raw'] if row['full_coverage'] else f"{row['coverage_fraction']:.1%} sensor coverage"
                draw.text((20, y), f"{label} {row['source_frame']} | {detail}", fill='#182231')
                y += 19
                with Image.open(out / row['scored_crop']) as img:
                    sheet.paste(img.resize((2 * width, 2 * height), Image.Resampling.NEAREST), (20, y))
                y += 2 * height + 4
            y += 36
        sheet.save(out / f'{side}_{kind}_comparison.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    out = parser.parse_args().out
    (out / 'crops').mkdir(parents=True, exist_ok=True)
    rows, references, identity, inputs, planes = run_projection(out)
    require(len(rows) == 48 and len(references) == 8 and len({r['scored_crop'] for r in rows}) == len(rows),
            'Frozen booth comparison is incomplete')
    csv_rows(out / 'crop_scores.csv', rows)
    comparison_images(out, rows, references)
    write(out / 'verification.json', {'status': 'verified', 'input_sha256': inputs,
                                      'code_sha256': sha(Path(__file__)), 'opencv': cv2.__version__,
                                      'tesseract': subprocess.check_output(['tesseract', '--version'], text=True).splitlines()[0],
                                      'plane_fits_from_frozen_corners': planes, 'reference_self_projections': identity,
                                      'eligible_rows': sum(row['full_coverage'] for row in rows),
                                      'total_rows': len(rows), 'alignment_search_radius_crop_px': ALIGNMENT_RADIUS,
                                      'max_projection_consistency_error_px': max(r['ray_projection_max_error_px'] for r in rows),
                                      'gaussian_updates': 0, 'room_score': None, 'advance_stage5': False,
                                      'outputs_sha256': {p.name: sha(p) for p in sorted(out.glob('*_comparison.png')) +
                                                         [out / 'crop_scores.csv']}})
    for side in planes:
        for mode in ('native', 'single_warp'):
            group = [r for r in rows if (r['side'], r['source_role'], r['text'], r['mode'], r['full_coverage']) ==
                     (side, 'targeted', 'line', mode, 1)]
            print(f"{side} {mode}: {sum(r['ocr_exact'] for r in group)}/{len(group)} exact body reads", flush=True)


if __name__ == '__main__':
    main()
