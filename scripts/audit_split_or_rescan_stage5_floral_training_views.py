"""Inspect the floral supervision at its original pixel sampling using archived models."""

from dataclasses import replace

import cv2
import numpy as np
import torch

import run_split_or_rescan_stage5_floral as floral
from screen_split_or_rescan_stage5_panel import rect, transcript


ROOT = floral.OUT
OUT = ROOT / 'followup/training_view_audit'
MATRIX = ROOT / 'matrix'
GRADIENT = ROOT / 'followup/gradient_photo_v1'
read, sha, require = floral.read, floral.sha, floral.require
replay = floral.replay


def save(name, pixels):
    require(cv2.imwrite(str(OUT / name), pixels), f'Could not save {name}')


def labeled(image, label, factor=3):
    patch = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)
    panel = cv2.copyMakeBorder(patch, 22, 4, 4, 4, cv2.BORDER_CONSTANT, value=(240, 240, 240))
    cv2.putText(panel, label, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 0, 0), 1, cv2.LINE_AA)
    return panel


def archived_models(seed, case, frames):
    root = MATRIX / f'seed{seed}'
    warm = root / 'warm.pt'
    warm_sha = read(root / 'warm.json')['checkpoint_sha256']
    yield 'Warm fit', replay.matrix.check_file(warm, warm_sha), True
    releases = read(MATRIX / 'score_release.json')['model_sha256']
    for name, folder, placement, digest in (
        ('Native replay', MATRIX, 'AA', releases[f'{seed}/AA']),
        ('RGB replay', MATRIX, case, releases[f'{seed}/{case}']),
        ('Gradient replay', GRADIENT, case, read(GRADIENT / 'score_release.json')[f'{seed}/{case}']),
    ):
        branch = folder / f'seed{seed}' / placement
        receipt = read(branch / 'receipt.json')
        require(receipt['start_sha256'] == warm_sha and receipt['sha256']['model.pt'] == digest
                and receipt['photo_frames'] == ([] if placement == 'AA' else frames),
                f'Model/assignments differ for {branch}')
        yield name, replay.matrix.check_file(branch / 'model.pt', digest), False


@torch.inference_mode()
def main():
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    candidate = replace(floral.source(), out=ROOT / 'source_map_v2', spec=ROOT / 'source_spec_crop_v2.json')
    scene = floral.shared.confirmation.ConfirmationScene(candidate, OUT)
    require(read(OUT / 'protocol.json') == read(MATRIX / 'protocol.json'), 'Changed source protocol')
    archive = floral.Archive(read(candidate.spec)['scene'])
    scene.views = {f: replay.f32(scene.pose4[f]) for f in scene.poses}
    scene.pixel_center_k = scene.k.copy()
    scene.pixel_center_k[:2, 2] -= .5
    audit = {}
    for word, case in zip(scene.words, ('CA', 'AC'), strict=True):
        frames = scene.roles[word]['targeted']
        audit[word] = {}
        for frame in frames:
            print(word, frame, flush=True)
            name = f'{word}_{frame:05d}'
            quad = np.float32(scene.records[word][frame]['quad'])
            x, y, w, h = cv2.boundingRect(quad)
            x0, y0 = max(0, x - 18), max(0, y - 18)
            photo, size = scene.photo(word, frame)
            pose, intrinsics, rgb, (_, outer, inner) = photo
            cw, ch = size
            source = cv2.cvtColor(np.rint(rgb[0].cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            raw_path = archive.source_image(frame)
            raw = cv2.imread(str(raw_path))
            require(raw.shape == (540, 960, 3), f'Unexpected native dimensions {frame}')
            xs = archive.map1[y0:y0 + ch, x0:x0 + cw]
            ys = archive.map2[y0:y0 + ch, x0:x0 + cw]
            rx0, ry0 = max(0, int(xs.min())), max(0, int(ys.min()))
            rx1, ry1 = min(960, int(np.ceil(xs.max())) + 1), min(540, int(np.ceil(ys.max())) + 1)
            raw_crop = raw[ry0:ry1, rx0:rx1]
            save(f'{name}_raw.png', raw_crop)
            save(f'{name}_source.png', source)
            q = quad - np.float32([x0, y0])
            projected = scene.quad(word, frame) - [x0, y0]
            crop_w, crop_h = scene.targets[word]['crop_size']
            ocr_h = cv2.getPerspectiveTransform(q, rect((0, 0, crop_w - 1, crop_h - 1)))

            def inspect(image):
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                crop = cv2.warpPerspective(gray, ocr_h, (crop_w, crop_h))
                return transcript(crop, False)

            xy = np.rint(q).astype(np.int32)
            overlay = source.copy()
            cv2.polylines(overlay, [xy], True, (0, 200, 40), 1)
            cv2.polylines(overlay, [np.rint(projected).astype(np.int32)], True, (30, 160, 255), 1)
            cv2.polylines(overlay, list(cv2.findContours(inner.cpu().numpy().astype(np.uint8),
                                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]),
                          True, (255, 190, 35), 1)
            panels = [labeled(raw_crop, 'Raw archive'), labeled(source, 'Replay input'),
                      labeled(overlay, 'Word / projected / inner mask')]
            height = max(panel.shape[0] for panel in panels)
            rows = [np.hstack([cv2.copyMakeBorder(panel, 0, height - panel.shape[0], 0, 0,
                                                cv2.BORDER_CONSTANT, value=(240, 240, 240))
                               for panel in panels])]
            entry = {
                'source_sha256': sha(scene.paths[frame]), 'raw_sha256': sha(raw_path),
                'full_image_size': [960, 540], 'viewport_origin': [x0, y0], 'viewport_size': list(size),
                'raw_crop_origin': [rx0, ry0], 'view_world_to_camera': scene.pose4[frame].tolist(),
                'viewport_intrinsics': intrinsics.cpu().tolist(),
                'source_ocr': scene.targets[word]['roles'][str(frame)]['ocr'],
                'source_ocr_with_reconstruction_polarity': inspect(source), 'quad_crop_xy': q.tolist(),
                'projected_fit_quad_crop_xy': projected.tolist(),
                'quad_height_px': float(np.linalg.norm(q[2:] - q[[1, 0]], axis=1).mean()),
                'outer_mask_pixels': int(outer.sum()), 'inner_mask_pixels': int(inner.sum()),
                'seeds': {},
            }
            for seed in replay.matrix.SEEDS:
                panels = []
                entry['seeds'][seed] = {}
                for index, (label, path, warm) in enumerate(archived_models(seed, case, frames)):
                    state = torch.load(path, map_location='cpu', weights_only=True)
                    params = {key: value.cuda() for key, value in (state['params'] if warm else state).items()}
                    rendered = replay.render(params, pose, intrinsics, size)[0]
                    image = cv2.cvtColor(rendered[0].mul(255).round().clamp(0, 255).byte().cpu().numpy(), cv2.COLOR_RGB2BGR)
                    save(f'{name}_{seed}_{index}.png', image)
                    panels.append(labeled(image, f'{seed} {label}'))
                    entry['seeds'][seed][label] = {'ocr': inspect(image), 'model_sha256': sha(path)}
                rows.append(np.hstack(panels))
            width = max(row.shape[1] for row in rows)
            save(f'{name}_comparison.png', np.vstack([
                cv2.copyMakeBorder(row, 0, 0, 0, width - row.shape[1], cv2.BORDER_CONSTANT, value=(240, 240, 240))
                for row in rows
            ]))
            audit[word][frame] = entry
    replay.write(OUT / 'training_views.json', audit)


if __name__ == '__main__':
    main()
