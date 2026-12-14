"""Test fixed-geometry, photo-projected body updates on development views."""

from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
import torch
from torch.nn.functional import grid_sample

import run_split_or_rescan_booth_compositing_replay as matched
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_joint import capture_camera
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, load_png, render
from score_split_or_rescan_booth_joint import require


replay = matched.replay
body_fit = replay.body_fit
OUTPUT = matched.OUTPUT.with_name('stage4_booth_right_projected_repair_20261201')
TRACE = (0, 25, 50, 100)


def projected_views(booth, dev, photo_frames):
    panel = booth.setup['right']
    quad = booth.regions['right']['line']
    views = {}
    for photo in photo_frames:
        source = panel['cameras']['targeted'][str(photo)]
        rgb = cv2.cvtColor(load_png(source['image'], source['rgb_sha256'], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        for frame, camera in dev.items():
            pose, k = capture_camera(booth.cameras, frame)
            views[photo, frame] = body_fit.prepare_view(source, {'pose': pose, 'k_opencv': k}, quad,
                camera['crop_h'], camera['size'], booth.size, rgb, camera['view'], camera['k'],
                camera['reference'], camera['ref'])
    return views


class BodyAppearance:
    def __init__(self, params, rows):
        self.rows = rows
        _, logits, rgb = body_fit.body_state(params, rows)
        self.logits = torch.nn.Parameter(logits.detach().clone())
        self.rgb = torch.nn.Parameter(rgb.detach().clone())
        self.optimizer = torch.optim.Adam([{'params': [self.rgb], 'lr': .018},
                                           {'params': [self.logits], 'lr': .04}])

    def update(self, params, camera):
        self.optimizer.zero_grad(set_to_none=True)
        active = body_fit.fitted_params({key: p.detach() for key, p in params.items()},
                                        self.rows, self.logits, self.rgb)
        pixels, _, _ = render(active, camera['view'], camera['roi_k'], camera['roi_size'])
        patch = grid_sample(pixels.permute(0, 3, 1, 2), camera['grid'], align_corners=True)[0].permute(1, 2, 0)
        error = patch - camera['target']
        rgb = (error.square().mean(dim=-1) * camera['weight']).mean()
        edge = error.diff(dim=0).abs().mean() + error.diff(dim=1).abs().mean()
        loss = rgb + .15 * edge
        loss.backward()
        self.optimizer.step()
        with torch.no_grad():
            self.rgb.clamp_(0, 1)
            self.logits.clamp_(-8, 8)
            params['opacities'][self.rows] = self.logits
            params['sh0'][self.rows, 0] = (self.rgb - .5) / body_fit.SH_DC
        return float(loss.detach())


def main():
    OUTPUT.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    protocol_path = matched.OUTPUT/'protected_protocol.json'
    replay_hash = sha(protocol_path)
    replay.previous.OUTPUT = replay.tight.OUTPUT = OUTPUT
    _, _, _, booth, _, protocol = replay.previous.prepare()
    dev = replay.fitted.development_views(booth, OUTPUT)
    views = projected_views(booth, dev, protocol['right_package'])
    recipe = read(matched.OUTPUT/'protected_protocol.json')
    wall = matched.protected.WallViews(booth, recipe['wall_development_views'], OUTPUT)
    freeze(OUTPUT/'probe.json', {
        'runner_sha256': sha(Path(__file__)), 'replay_protocol_sha256': replay_hash,
        'success_measure': 'Exact right body OCR on four development views, then lower mean CER',
        'uses_heldout_metrics': False, 'updates': 100, 'seeds': protocol['seeds'],
        'source_plans': ['alternate_913_939', 'only_939'],
        'objective': 'Stroke-weighted RGB MSE plus .15 RGB gradient L1, full-booth body crop',
        'trainable': ['1282 body sh0', '1282 body opacity logits'], 'control': 'Unchanged original endpoint',
    })
    scores, wall_scores, results, losses, input_hashes = [], [], [], [], {}
    for seed in protocol['seeds']:
        model = f'seed{seed}/original/model.pt'
        receipt_path = (matched.OUTPUT/model).with_name('receipt.json')
        deadline = monotonic() + 400
        while not receipt_path.exists() and monotonic() < deadline:
            sleep(2)
        receipt = read(receipt_path)
        digest = sha(matched.OUTPUT/model)
        require(digest == receipt['artifacts']['model.pt'] and receipt['protocol_sha256'] == replay_hash
                and receipt['seed'] == seed and receipt['arm'] == 'original', 'Changed original endpoint')
        input_hashes[model] = digest
        anchor = torch.load(matched.OUTPUT/model, map_location='cuda', weights_only=True)
        with np.load(replay.tight.source_paths(seed)['allocation']) as allocation:
            body = torch.from_numpy(allocation['right'][:matched.protected.BODY_ROWS].copy()).cuda()
        root = OUTPUT/f'seed{seed}'
        for variant, sources in (('alternate_913_939', (913, 939)), ('only_939', (939,))):
            current = {key: p.clone() for key, p in anchor.items()}
            fit = BodyAppearance(current, body)
            for count in range(101):
                if count in TRACE:
                    folder = root/variant/f'update{count}'
                    folder.mkdir(parents=True, exist_ok=True)
                    text = matched.protected.text_measure(current, dev, booth.size, folder)
                    scores.extend({'seed': seed, 'variant': variant, 'count': count, **row} for row in text)
                    wall_scores.extend({'seed': seed, 'variant': variant, 'count': count, **row}
                                       for row in wall.measure(current))
                    exact = sum(row['ocr_exact'] for row in text)
                    cer = float(np.mean([row['cer'] for row in text]))
                    results.append({'seed': seed, 'variant': variant, 'count': count, 'exact': exact, 'mean_cer': cer})
                    print(f'{seed} {variant} {count}: {exact}/{len(dev)}, CER {cer:.3f}', flush=True)
                if count < 100:
                    photo = sources[count % len(sources)]
                    frame = list(dev)[(count // len(sources)) % len(dev)]
                    loss = fit.update(current, views[photo, frame])
                    require(np.isfinite(loss), 'Nonfinite appearance fit')
                    losses.append({'seed': seed, 'variant': variant, 'update': count + 1, 'photo': photo,
                                   'render_frame': frame, 'loss': loss})
            body_fit.verify_changes(anchor, current, body, [], protocol['gaussians'])
            torch.save({key: p.cpu() for key, p in current.items()}, root/variant/'model.pt')
    for name, rows in (('body_scores', scores), ('wall_scores', wall_scores), ('summary', results), ('updates', losses)):
        csv_rows(OUTPUT/f'{name}.csv', rows)
    freeze(OUTPUT/'inputs.json', input_hashes)
    write(OUTPUT/'verification.json', {'status': 'verified', 'sha256': {
        p.relative_to(OUTPUT).as_posix(): sha(p) for p in sorted(OUTPUT.rglob('*'))
        if p.is_file() and p.name != 'verification.json'}})


if __name__ == '__main__':
    main()
