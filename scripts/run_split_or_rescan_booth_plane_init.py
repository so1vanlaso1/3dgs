"""Measure text retained by initializing the reserved right booth rows from frame 939."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

import compare_split_or_rescan_booth_right as previous
import run_split_or_rescan_booth_text_freeze as tight
import score_split_or_rescan_booth_text_freeze as replay
from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_exposure import freeze, score
from run_split_or_rescan_stage3 import csv_rows, f32, load_png, restore, update
from score_split_or_rescan_booth_joint import compare_detail, compare_room, require, verify_arm

OUTPUT = previous.OUTPUT.with_name('stage4_booth_right_plane_init_20261201')
FRAME = 939
SIGMA_FRACTION = .60
OPACITY = .94


def quad_edges(quad):
    return (quad[1] - quad[0] + quad[2] - quad[3]) / 2, (quad[3] - quad[0] + quad[2] - quad[1]) / 2


def texture(booth, count):
    source = booth.setup['right']['cameras']['targeted'][str(FRAME)]
    rgb = cv2.cvtColor(load_png(source['image'], source['rgb_sha256'], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    pose, k = np.asarray(source['pose']), np.asarray(source['k_opencv'])
    line, heading = [booth.regions['right'][kind] for kind in tight.KEYS]
    areas = [np.linalg.norm(np.cross(*quad_edges(quad))) for quad in (line, heading)]
    line_count = round(count * areas[0] / sum(areas))
    blocks = []
    for kind, quad, cells in zip(tight.KEYS, (line, heading), (line_count, count-line_count)):
        u, v = quad_edges(quad)
        width, height = np.linalg.norm(u), np.linalg.norm(v)
        ny = max(1, round(np.sqrt(cells * height / width)))
        nx, remaining = divmod(cells, ny)
        columns = [nx + (row < remaining) for row in range(ny)]
        uv = np.concatenate([np.column_stack(((np.arange(n)+.5)/n, np.full(n, (row+.5)/ny)))
                             for row, n in enumerate(columns)])
        x, y = uv.T[:, :, None]
        means = (1-x)*(1-y)*quad[0] + x*(1-y)*quad[1] + x*y*quad[2] + (1-x)*y*quad[3]
        pixels, depths = project(means, pose, k)
        require((depths > 0).all() and (pixels >= 0).all() and
                (pixels < np.asarray(rgb.shape[1::-1])-1).all(), 'Texture samples outside frame 939')
        colors = cv2.remap(rgb.astype(np.float32), pixels[:, 0:1].astype(np.float32),
                           pixels[:, 1:2].astype(np.float32), cv2.INTER_LINEAR)[:, 0] / 255.
        tangent = u / width
        normal = np.cross(u, v)
        normal /= np.linalg.norm(normal)
        quat = Rotation.from_matrix(np.column_stack((tangent, np.cross(normal, tangent), normal))).as_quat()
        sigma = SIGMA_FRACTION * np.array([width / (cells/ny), height / ny])
        scales = np.log([*sigma, .10 * min(sigma)])
        # Local projection gives the actual footprint in the source photograph.
        axes = (tangent * sigma[0], np.cross(normal, tangent) * sigma[1])
        footprint = [float(np.median(np.linalg.norm(project(means+axis, pose, k)[0]-pixels, axis=1)))
                     for axis in axes]
        blocks.append((means, colors, quat[[3, 0, 1, 2]], scales,
                       {'kind': kind, 'rows': cells, 'sigma_mm': (np.exp(scales)*1000).tolist(),
                        'source_sigma_px': footprint, 'grid_height': ny}))
    return blocks


@torch.no_grad()
def initialize(params, optimizers, rows, blocks):
    excluded = torch.ones(len(params['means']), dtype=torch.bool, device='cuda')
    excluded[rows] = False
    before = {key: value[excluded] for key, value in params.items()}
    moment_keys = ('exp_avg', 'exp_avg_sq')
    optimizer_before = {key: {name: state[name][excluded] for name in moment_keys}
                        for key,opt in optimizers.items() if (state := opt.state[params[key]])}
    offset = 0
    for means, colors, quat, scales, detail in blocks:
        subset = rows[offset:offset+detail['rows']]
        params['means'][subset] = f32(means)
        params['quats'][subset] = f32(quat)
        params['scales'][subset] = f32(scales)
        params['opacities'][subset] = np.log(OPACITY/(1-OPACITY))
        params['sh0'][subset] = f32((colors-.5)/.28209479177387814)[:, None]
        params['shN'][subset] = 0
        offset += len(subset)
    for key, opt in optimizers.items():
        for name in moment_keys:
            if name in opt.state[params[key]]:
                opt.state[params[key]][name][rows] = 0
    require(offset == len(rows) and all(tight.bit_equal(p[excluded], before[k]) for k, p in params.items()) and
            all(tight.bit_equal(optimizers[k].state[params[k]][name][excluded], value)
                for k, states in optimizer_before.items() for name, value in states.items()),
            'Initialization touched an off-panel row')


def train(seed, booth, photos, protocol, schedule):
    root = OUTPUT / f'seed{seed}'
    for stage in ('warm', 'initialized', 'replay'):
        (root / stage).mkdir(parents=True, exist_ok=True)
    paths = tight.source_paths(seed)
    params, original, _ = restore(paths['start'], np.random.default_rng(seed))
    with np.load(paths['allocation']) as allocations:
        reserved = allocations['right']
        require(len(np.unique(reserved)) == len(reserved) and not np.intersect1d(reserved, allocations['left']).size
                and np.all((reserved >= 0) & (reserved < protocol['gaussians'])), 'Invalid reserved indices')
    rows = torch.as_tensor(reserved, device='cuda', dtype=torch.long)
    score(root/'warm', booth, params, 0)
    clock = perf_counter()
    blocks = texture(booth, len(rows))
    initialize(params, original, rows, blocks)
    require(all(torch.isfinite(value).all() for value in params.values()), 'Nonfinite plane initialization')
    init_seconds = perf_counter() - clock
    score(root/'initialized', booth, params, 0)
    torch.save({key: value.detach().cpu() for key,value in params.items()}, root/'initialized/model.pt')
    clock = perf_counter()
    photo = tight.PhotoAdam(params, rows)
    slabs = tuple(tight.TextSlab(booth.regions['right'][kind]) for kind in tight.KEYS)
    events = list(tight.schedule_events(schedule, protocol['right_package'], protocol))
    checks, updates = [], []
    for step, (role, frame) in enumerate(events, protocol['warm_updates']):
        if role == 'extra_targeted':
            loss, check = tight.photo_update(step, params, original, photo, slabs, photos['right', frame], booth.size)
            checks.append({**check, 'frame': frame})
        else:
            loss = update(step, params, original, booth.fit_sample(frame), booth.size)
        updates.append({'step':step, 'role':role, 'frame':frame, 'loss':loss})
    require(len(params['means']) == protocol['gaussians'] and all(np.isfinite(row['loss']) for row in updates),
            'Invalid matched replay')
    elapsed = perf_counter() - clock
    score(root/'replay', booth, params, len(events))
    torch.save({key: value.detach().cpu() for key,value in params.items()}, root/'replay/model.pt')
    csv_rows(root/'replay/updates.csv', updates)
    csv_rows(root/'replay/freeze_checks.csv', checks)
    proof = replay.verify_update_schedule(root/'replay', schedule, protocol['right_package'], protocol)
    require(proof == [(row['step'], row['frame']) for row in checks], 'Photo replay audit mismatch')
    write(root/'receipt.json', {'seed':seed, 'gaussians':len(params['means']), 'off_panel_bitwise':True,
          'grids':[block[-1] for block in blocks], 'initialization_s':init_seconds, 'training_s':elapsed,
          'action_with_archive_s': init_seconds + elapsed + protocol['archive_seconds'],
          'artifacts':{str(p.relative_to(root)):sha(p) for p in root.glob('*/*') if p.suffix in ('.csv','.pt')}})
    print(f'Seed {seed} initialized and replayed in {elapsed:.1f}s', flush=True)


def main():
    cv2.setNumThreads(2)
    OUTPUT.mkdir(exist_ok=True)
    verified = previous.check_record(previous.OUTPUT)
    prior_output = previous.OUTPUT
    previous.OUTPUT = tight.OUTPUT = OUTPUT
    base, _, old, booth, photos, protocol = previous.prepare()
    freeze(OUTPUT/'initialization.json', {'source_frame':FRAME, 'sigma_fraction':SIGMA_FRACTION, 'opacity':OPACITY,
           'reset_moved_rows_adam_moments':True, 'source_camera':base['panels']['right']['cameras']['targeted'][str(FRAME)],
           'script_sha256':sha(Path(__file__)), 'reference_run_sha256':sha(prior_output/'verification.json')})
    for seed in protocol['seeds']:
        paths = tight.source_paths(seed)
        schedule = read(paths['schedule'])
        if not (OUTPUT/f'seed{seed}/receipt.json').exists():
            train(seed, booth, photos, protocol, schedule)

    per_seed, text_rows, room_rows = [], [], []
    with TemporaryDirectory(dir=OUTPUT) as scratch:
        scratch = Path(scratch)
        for seed in protocol['seeds']:
            root, paths = OUTPUT/f'seed{seed}', tight.source_paths(seed)
            control = paths['original'].parent
            verify_arm(tight.BOOTH, seed, 'original', old['arms']['original'], old, base, read(paths['schedule']))
            receipt = read(root/'receipt.json')
            require(all(sha(root/name) == digest for name,digest in receipt['artifacts'].items()), 'Changed output')
            prior = prior_output/f'seed{seed}/right'
            prior_receipt = prior/'receipt.json'
            require(sha(prior_receipt) == verified['photo_receipts_sha256'][str(prior_receipt)] and
                    all(sha(prior/name) == digest for name,digest in read(prior_receipt)['artifacts'].items()),
                    'Changed uninitialized comparison')
            horizon = protocol['core_updates'] + protocol['extra_updates']
            def scores(folder, n):
                return replay.verify_model_scores(folder, scratch, booth, protocol['gaussians'], n)

            def saved_scores(folder):
                detail = {(r['side'], int(r['frame']), r['text']):r for r in previous.replay.read_csv(folder/'detail.csv')}
                room = {int(r['frame']):r for r in previous.replay.read_csv(folder/'room.csv')}
                return detail, room

            warm = saved_scores(root/'warm')
            init = scores(root/'initialized', 0)
            final = scores(root/'replay', horizon)
            original = scores(control, horizon)
            uninitialized = saved_scores(prior)
            for name, baseline, result in (('initial_vs_warm', warm, init), ('final_vs_original', original, final),
                                            ('final_vs_uninitialized', uninitialized, final)):
                detail = compare_detail(seed,name,baseline[0],result[0])
                room, stats = compare_room(seed,name,baseline[1],result[1],protocol['room_guard'])
                text_rows.extend(detail)
                room_rows.extend(room)
                per_seed.append({'seed':seed,'comparison':name,**stats,
                                 **{f'right_{kind}_exact':sum(r['exact'] for r in detail if r['side']=='right' and r['text']==kind)
                                    for kind in tight.KEYS},
                                 'right_line_gain':sum(r['exact_gain'] for r in detail if r['side']=='right' and r['text']=='line'),
                                 'wall_pass':receipt['action_with_archive_s'] <= protocol['action_wall_cap_s']})
            print(f'Seed {seed} verified', flush=True)
    for name, rows in (('per_seed.csv',per_seed), ('text_pairs.csv',text_rows), ('room_pairs.csv',room_rows)):
        csv_rows(OUTPUT/name, rows)
    final = [r for r in per_seed if r['comparison']=='final_vs_original']
    gain = [r['seed'] for r in final if r['right_line_gain'] > 0 and r['room_pass'] and r['wall_pass']]
    pass_seeds = [r['seed'] for r in final if r['room_pass']]
    qualifications = len(pass_seeds)==len(final) and all(r['wall_pass'] for r in final) and len(gain)>=protocol['repeated_exact_gain_seeds']
    refit = read(tight.BOOTH/'decision.json')['refit_qualified']
    write(OUTPUT/'decision.json', {'room_pass_seeds':pass_seeds,'gain_within_limits_seeds':gain,
          'qualifies':qualifications,'refit_qualified':refit,'advance_stage5':qualifications and refit})


if __name__ == '__main__':
    main()
