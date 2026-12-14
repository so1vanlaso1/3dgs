"""Compare photo projection and zero-update left-panel composites on development views."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

import run_split_or_rescan_stage5_booth as booth
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_stage3 import csv_rows, load_png, render, restore
from score_split_or_rescan_booth_projection import geometry, warp_crop
from score_split_or_rescan_stage2 import centered_crop, cer, ocr


OUT = booth.OUT.with_name('stage5_booth_left_suffix_20261201')
ANSWER = 'into the hidden depths of its'
SUFFIX = 'of its'
X_SUFFIX = 400
SEEDS = (43, 71, 101)


def render_crop(model, view, size, crop_size, background=0.):
    rgb, alpha, _ = render(model, view['view_t'], view['k_t'], size)
    gray = cv2.cvtColor(((rgb + (1-alpha) * background)[0].clamp(0, 1).cpu().numpy()*255)
                        .round().astype(np.uint8), cv2.COLOR_RGB2GRAY)
    patch = centered_crop(gray, view['crop_h'], crop_size)
    opacity = centered_crop(alpha[0, :, :, 0].cpu().numpy(), view['crop_h'], crop_size)
    return patch, opacity


@torch.no_grad()
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = read(booth.BOOTH / 'input_freeze.json')
    panel = frozen['panels']['left']
    refit = booth.OUT / 'left_C_refit'
    fit_receipt = read(refit / 'receipt.json')
    frames = fit_receipt['validation_dev']
    require = booth.require
    held_out = set(frozen['holdout']) if 'holdout' in frozen else set()
    for block in frozen['panels'].values():
        held_out.update(block['roles']['score'])
    held_out.update(read(booth.OUT / 'matrix_protocol.json')['heldout_room_frames'])
    require(not set(frames) & (held_out | set(fit_receipt['fit_dev'])), 'Validation camera leakage')
    views = booth.gpu_views(panel, frames)
    shape = tuple(booth.DIMENSIONS['line'])
    size = tuple(booth.SIZE)
    geom = booth.panel_geometry(panel)
    basis = np.stack([geom['u_dir'], geom['v_dir']], axis=1)
    body_fit = torch.load(booth.matrix.check_file(refit / 'body.pt', fit_receipt['body_sha256']),
                          map_location='cuda', weights_only=True)
    params_hashes, crops, rows = {}, {}, []

    def record(frame, name, patch, seed=0, alpha=None):
        path = OUT / f'{frame}_{seed}_{name}.png'
        cv2.imwrite(str(path), patch)
        suffix = patch[:, X_SUFFIX:]
        full_read, tail_read = ocr(patch), ocr(suffix)
        row = {'frame': frame, 'seed': seed, 'mode': name, 'line_read': full_read,
               'line_exact': int(full_read == ANSWER), 'line_cer': cer(full_read, ANSWER),
               'suffix_read': tail_read, 'suffix_exact': int(tail_read == SUFFIX),
               'suffix_cer': cer(tail_read, SUFFIX), 'suffix_contrast': float(np.ptp(np.percentile(suffix, [5, 95]))),
               'suffix_alpha': '' if alpha is None else float(alpha[:, X_SUFFIX:].mean()),
               'render_sha256': sha(path)}
        if alpha is not None:
            cv2.imwrite(str(OUT / f'{frame}_{seed}_{name}_alpha.png'), (255*alpha).round().astype(np.uint8))
        rows.append(row)
        crops[frame, seed, name] = patch

    refs = {}
    for frame, view in views.items():
        target = panel['cameras']['fit'][str(frame)]
        reference = centered_crop(load_png(target['image'], target['rgb_sha256'], cv2.IMREAD_GRAYSCALE),
                                  view['crop_h'], shape)
        record(frame, 'reference', reference)
        refs[frame] = reference
        for photo in fit_receipt['frames']:
            source = panel['cameras']['targeted'][str(photo)]
            gray = load_png(source['image'], source['rgb_sha256'], cv2.IMREAD_GRAYSCALE)
            h, pixels, _, _ = geometry(source, target, geom['center'], basis, geom['normal'],
                                       view['crop_h'], shape, size)
            patch, support = warp_crop(gray, h, view['crop_h'], shape, pixels, native=True)
            require(support.all(), f'Incomplete left line projection {photo}/{frame}')
            record(frame, f'photo{photo}', patch)

    dev_hash = read(booth.combined.OUTPUT / 'verification.json')['sha256']
    for seed in SEEDS:
        paths = booth.tight.source_paths(seed)
        receipt = read(paths['start'].parent / 'receipt.json')
        allocation = booth.matrix.check_file(paths['allocation'], receipt['allocation_sha256'])
        params_hashes[str(allocation)] = sha(allocation)
        with np.load(allocation) as arrays:
            body = torch.from_numpy(arrays['left'][:booth.refit.BODY_ROWS].copy()).cuda()
        base = booth.combined.OUTPUT / f'seed{seed}/starts/orig_start.pt'
        booth.matrix.check_file(base, dev_hash[f'seed{seed}/starts/orig_start.pt'])
        params_hashes[str(base)] = sha(base)
        start, optim, _ = restore(base, np.random.default_rng(seed))
        for case in ('AA', 'CA'):
            root = booth.OUT / f'seed{seed}' / case
            arm = read(root / 'receipt.json')
            if 'archive_model' in arm:
                path = booth.matrix.check_file(Path(arm['archive_model']), arm['model_sha256'])
            else:
                path = booth.matrix.check_file(root / 'model.pt', arm['sha256']['model.pt'])
            digest = sha(path)
            params_hashes[str(path)] = digest
            model = torch.load(path, map_location='cuda', weights_only=True)
            require(len(model['means']) == booth.matrix.CAP, 'Changed Gaussian count')
            if case == 'AA':
                for frame, view in views.items():
                    patch, alpha = render_crop(model, view, size, shape)
                    record(frame, f'{case}_full', patch, seed, alpha)
                continue
            suppressed = torch.as_tensor(arm['suppressed_rows'], dtype=torch.long, device='cuda')
            booth.install_body(start, optim, body, body_fit, suppressed)
            isolated = {key: p[body] for key, p in model.items()}
            center, normal = (torch.as_tensor(geom[key], device='cuda', dtype=torch.float32)
                              for key in ('center', 'normal'))
            front = (model['means']-center) @ normal > .0005
            front[body] = False
            no_front = {key: p[~front] for key, p in model.items()}
            states = {'CA_start': start, 'CA_full': model, 'CA_isolated': isolated, 'CA_no_front': no_front}
            for frame, view in views.items():
                paper = float(np.percentile(refs[frame][:, X_SUFFIX:], 85)/255)
                for mode, state in states.items():
                    patch, alpha = render_crop(state, view, size, shape, paper if mode == 'CA_isolated' else 0.)
                    record(frame, mode, patch, seed, alpha)
        del start, optim
        print(f'Finished zero-update seed {seed}', flush=True)

    csv_rows(OUT / 'scores.csv', rows)
    summary = []
    for mode in dict.fromkeys(row['mode'] for row in rows):
        selected = [row for row in rows if row['mode'] == mode]
        summary.append({'mode': mode, 'crops': len(selected),
                        'exact_line': sum(r['line_exact'] for r in selected),
                        'exact_suffix': sum(r['suffix_exact'] for r in selected),
                        'mean_line_cer': float(np.mean([r['line_cer'] for r in selected])),
                        'mean_suffix_cer': float(np.mean([r['suffix_cer'] for r in selected])),
                        'mean_suffix_contrast': float(np.mean([r['suffix_contrast'] for r in selected]))})
    csv_rows(OUT / 'summary.csv', summary)
    columns = ((0, 'reference'), (0, 'photo920'), (0, 'photo968'), (43, 'AA_full'),
               (43, 'CA_start'), (43, 'CA_full'), (43, 'CA_isolated'), (43, 'CA_no_front'))
    sheet = Image.new('RGB', (110*len(columns), 56*len(frames)+22), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, (seed, mode) in enumerate(columns):
        draw.text((110*i+3, 2), mode, fill='black')
        for j, frame in enumerate(frames):
            y = 22+56*j
            draw.text((110*i+3, y), str(frame), fill='black')
            sheet.paste(Image.fromarray(crops[frame, seed, mode][:, X_SUFFIX:]), (110*i+3, y+14))
    sheet.save(OUT / 'suffixes_seed43.png')
    write(OUT / 'verification.json', {'updates': 0, 'heldout_overlap': [], 'validation_frames': frames,
          'suffix_start_x': X_SUFFIX, 'inputs': params_hashes,
          'sha256': {p.name: sha(p) for p in OUT.iterdir() if p.is_file() and p.name != 'verification.json'}})


if __name__ == '__main__':
    cv2.setNumThreads(2)
    run()
