"""Measure the split children's contribution to source-defined strokes on released photo views."""

import cv2
import numpy as np
import torch

import audit_split_or_rescan_stage5_clothing_strokes as audit
from gsplat import rasterization
from iphone_rescan_a05 import render_state


OUT = audit.ROOT / 'stroke_contributors'
read, require, replay = audit.read, audit.require, audit.replay


def source_masks(photo, quad, word):
    # Select native camera pixels in the central letters, avoiding the adjacent line on BEDDING.
    h, w = photo.shape
    y, x = np.indices((h, w), dtype=np.float32)
    to_uv = cv2.getPerspectiveTransform(quad, audit.rect((0, 0, 1, 1)))
    u, v = cv2.perspectiveTransform(np.stack([x, y], -1), to_uv).transpose(2, 0, 1)
    top, bottom = (.28, .74) if word == 'UNDERWEAR' else (.48, .92)
    region = (u >= .25) & (u <= .72) & (v >= top) & (v <= bottom)
    detail = photo - cv2.GaussianBlur(photo, (0, 0), 1.2)
    low, high = np.quantile(detail[region], [.25, .75])
    require(low < 0 < high, 'Source lacks both stroke polarities')
    return region & (detail <= low), region & (detail >= high)


def overlay(photo, xy, ink, gap):
    rgb = cv2.cvtColor(photo.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    rgb[ink] = (.5 * rgb[ink] + [90, 45, 0]).astype(np.uint8)
    rgb[gap] = (.5 * rgb[gap] + [0, 105, 0]).astype(np.uint8)
    canvas = cv2.resize(rgb, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
    for x, y in xy:
        cv2.circle(canvas, (round(5*x+2), round(5*y+2)), 3, (0, 60, 245), 1, cv2.LINE_AA)
    return canvas


def project(positions, pose, camera):
    points = np.asarray(positions) @ pose[:3, :3].T + pose[:3, 3]
    uvw = points @ camera.T
    return uvw[:, :2] / uvw[:, 2:] - .5


@torch.inference_mode()
def measure(scene, word, frame, params, installation, tag, seed):
    (pose, camera, rgb, _), size = scene.photo(word, frame)
    photo = cv2.cvtColor(rgb[0].mul(255).round().cpu().numpy(), cv2.COLOR_RGB2GRAY)
    quad = np.float32(scene.records[word][frame]['quad'])
    x, y, _, _ = cv2.boundingRect(quad)
    quad -= [max(0, x-18), max(0, y-18)]
    ink, gap = source_masks(photo, quad, word)
    rgb_render, alpha, meta = replay.render(params, pose, camera, size)
    gray = cv2.cvtColor(rgb_render[0].clamp(0, 1).mul(255).round().cpu().numpy(), cv2.COLOR_RGB2GRAY)
    ids = torch.tensor(installation['row_ids'], device='cuda')
    require(len(ids.unique()) == 32, 'Unexpected split row count')
    state = render_state(params)
    features = torch.zeros((len(params['means']), 3), device='cuda')
    features[ids, 0] = 1
    # Full width at half maximum through the projected center along the text baseline.
    axis = (quad[1]-quad[0]) + (quad[2]-quad[3])
    dx, dy = axis / np.linalg.norm(axis)
    a, b, c = meta['conics'].unbind(-1)
    precision = dx**2*a + 2*dx*dy*b + dy**2*c
    width = (8*np.log(2)/precision).sqrt()
    visible = meta['gaussian_ids'].long()
    features[visible, 1] = (width <= 3).float()
    features[visible, 2] = width
    # Color-only rerender preserves the exact tile culling, ordering and transmittance.
    mapped, mask_alpha, _ = rasterization(*state[:4], features, pose[None], camera[None], *size,
                                          packed=True, near_plane=.05, far_plane=20.)
    require(torch.allclose(mask_alpha, alpha, atol=1e-6), 'Geometry differed on attribution render')
    opacity = alpha[0, :, :, 0].cpu().numpy()
    features_image = mapped[0].cpu().numpy()
    sampled = ink | gap
    require(opacity[sampled].min() > .01, 'Uncovered sample ray')
    fractions = features_image[sampled].sum(0) / opacity[sampled].sum()
    rows = dict(word=word, frame=frame, seed=seed, arm=tag, ink_pixels=int(ink.sum()),
                gap_pixels=int(gap.sum()), child_share=float(fractions[0]), narrow_share=float(fractions[1]),
                weighted_width_px=float(fractions[2]), source_contrast=float(photo[gap].mean()-photo[ink].mean()),
                render_contrast=float(gray[gap].mean()-gray[ink].mean()))
    if seed == 43:
        for label, points in [('initial', installation['positions']), ('final', params['means'][ids].cpu().numpy())]:
            xy = project(points, pose.cpu().numpy(), camera.cpu().numpy())
            audit.save(OUT / f'{word}_{frame}_{tag}_{label}.png', overlay(photo, xy, ink, gap))
    return rows


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for rank in (19, 30):
        source, matrix, _ = audit.panel.room(rank, read(audit.panel.REGISTRATION))
        scene = audit.trial.shared.confirmation.ConfirmationScene(source, audit.OUT / matrix.parent.name)
        require(read(scene.out / 'protocol.json') == read(matrix / 'protocol.json'), 'Protocol mismatch')
        scene.views = {f: replay.f32(pose) for f, pose in scene.pose4.items()}
        roots = {'plane': matrix.parent / 'plane_DA'}
        if rank == 19:
            roots['edge'] = audit.ROOT / 'edge_placement_development'
        word = scene.words[0]
        for tag, root in roots.items():
            for seed in replay.matrix.SEEDS:
                branch = root / f'seed{seed}/DA'
                if tag == 'plane':
                    seal = read(root / 'score_release.json')[str(seed)]
                    replay.matrix.check_file(branch / 'installation.json', seal['installation.json'])
                    digest = seal['model.pt']
                else:
                    seal = read(root / 'pre_score_release.json')
                    receipt = read(replay.matrix.check_file(branch / 'receipt.json', seal[str(seed)]))
                    digest = receipt['sha256']['model.pt']
                checkpoint = replay.matrix.check_file(branch / 'model.pt', digest)
                install = read(branch / 'installation.json')
                params = torch.load(checkpoint, weights_only=True, map_location='cuda')
                for frame in scene.roles[word]['targeted']:
                    row = measure(scene, word, frame, params, install, tag, seed)
                    rows.append({**row, 'model_sha256': digest})
    require(len(rows) == 18, 'Expected all paired training views')
    replay.csv_rows(OUT / 'attribution.csv', rows)


if __name__ == '__main__':
    run()
