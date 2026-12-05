"""Probe shared photo-replay context loss on the released beverage development room."""

from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from qualify_split_or_rescan_stage5_beverage import BEVERAGE
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import RATES, SCHEDULE_END, fit_loss
from run_split_or_rescan_stage5_observation_confirmation import ConfirmationScene, replay


def extra_update(step, params, optimizers, original, extra, scene):
    optimizers['means'].param_groups[0]['lr'] = RATES['means'] * .01 ** (step / (SCHEDULE_END - 1))
    pose, k, rgb, _ = scene.sample(original)
    original_loss = fit_loss(replay.render(params, pose, k, scene.size)[0], rgb)
    original_loss.backward()
    (pose, k, rgb, window), size = extra
    bounds, outer, inner = window
    pred = replay.render(params, pose, k, size)[0][:, bounds[0], bounds[1], :]
    detail_loss = .8 * (pred - rgb).abs()[:, outer].mean()
    detail_loss += .2 * (1 - replay.ssim_map(pred, rgb, True)[:, :, inner].mean())
    detail_loss.backward()
    for optim in optimizers.values():
        optim.step()
        optim.zero_grad(set_to_none=True)


def run():
    formal = BEVERAGE.out / 'confirmation'
    formal_decision = formal / 'confirmation_decision.json'
    assert not read(formal_decision)['formal_stage5_complete']
    out = BEVERAGE.out / 'context_development_probe'
    out.mkdir(exist_ok=True)
    scene = ConfirmationScene(BEVERAGE, formal)
    scene.load_cuda()
    seeds = (71, 101)
    photo_frames = scene.roles['LOVE']['targeted']
    photo_samples = {frame: scene.photo('LOVE', frame) for frame in photo_frames}
    freeze(out / 'probe.json', {
        'development_only': True, 'source_confirmation_sha256': sha(formal_decision), 'seeds': list(seeds),
        'recipe_sha256': sha(Path(__file__)), 'target': 'LOVE', 'photo_frames': photo_frames,
        'arms': {'core_only': 'Skip the 100 extra slots and keep all original core updates at their original steps.',
                 'joint_extra': 'At each extra slot sum the archived fixed Native extra-original loss and targeted photo loss before one optimizer step.'},
        'metrics': ['paired off-target mean and worst PSNR change', 'LOVE exact OCR', 'both targets exact OCR'],
    })
    results = []
    for seed in seeds:
        root = formal / f'seed{seed}'
        schedule = read(root / 'schedule.json')
        state = replay.matrix.check_file(root / 'warm.pt', read(root / 'warm.json')['checkpoint_sha256'])
        native_context = {r['frame']: float(r['off_target_psnr_db']) for r in replay.read_csv(root / 'AA/context.csv')}
        for arm in ('core_only', 'joint_extra'):
            branch = out / f'seed{seed}' / arm
            branch.mkdir(parents=True, exist_ok=True)
            params, optimizers, _ = replay.restore(state, np.random.default_rng(seed))
            original_extras = iter(schedule['extra'])
            started = perf_counter()
            for i, (role, frame) in enumerate(replay.schedule_events(schedule, photo_frames, replay.OPS)):
                step = replay.WARM_UPDATES + i
                if role == 'core_original':
                    replay.update(step, params, optimizers, scene.sample(frame), scene.size)
                elif arm == 'joint_extra':
                    extra_update(step, params, optimizers, next(original_extras), photo_samples[frame], scene)
            torch.cuda.synchronize()
            seconds = perf_counter() - started
            model = branch / 'model.pt'
            torch.save({name: value.detach().cpu() for name, value in params.items()}, model)
            del params, optimizers
            replay.score_endpoint(scene, branch)
            text = replay.read_csv(branch / 'text.csv')
            deltas = [(r['frame'], float(r['off_target_psnr_db']) - native_context[r['frame']])
                      for r in replay.read_csv(branch / 'context.csv')]
            frame, worst = min(deltas, key=lambda row: row[1])
            average = mean(value for _, value in deltas)
            row = {'seed': seed, 'arm': arm, 'seconds': seconds, 'LOVE_exact': sum(int(r['exact']) for r in text
                                                                                if r['target'] == 'LOVE'),
                   'room_exact': sum(int(r['exact']) for r in text), 'mean_db': average, 'worst_db': worst,
                   'worst_frame': int(frame), 'preservation_pass': average >= -.1 and worst >= -.5,
                   'model_sha256': sha(model), 'warm_sha256': sha(state), 'schedule_sha256': sha(root / 'schedule.json')}
            write(branch / 'receipt.json', row)
            results.append(row)
            print(seed, arm, row['LOVE_exact'], f'{average:.3f} / {worst:.3f} dB', flush=True)
    write(out / 'decision.json', {'formal_confirmation': False, 'results': results})


if __name__ == '__main__':
    run()
