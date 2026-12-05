"""Complete the Stage 5 panel-wise matrix on the qualified Newscan booth."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

import run_split_or_rescan_booth_body_refit_dev as refit
import run_split_or_rescan_booth_combined_dev as combined
import run_split_or_rescan_booth_text_freeze as tight
import run_split_or_rescan_stage5_matrix as matrix
from prepare_split_or_rescan_booth_joint import (
    OUTPUT as BOOTH, QUALIFICATION, REVISIT, SIZE, TARGETS, held_out_flow, native,
)
from register_split_or_rescan_stage2 import project, read, sha, write
from run_split_or_rescan_booth_joint import ordered_grid, project_mask
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, f32, load_png, restore, update
from score_split_or_rescan_stage3 import read_csv
from screen_split_or_rescan_booth_right import DIMENSIONS, initial_camera, rectify
from stray_scanner_reconstruct import columns, read_csv as load_odometry


FINAL = matrix.ROOT / 'stage4_booth_right_final_20261201'
OUT = matrix.ROOT / 'stage5_booth_matrix_20261201'
SIDES = ('left', 'right')
require = matrix.require


def panel_geometry(panel, kind='line'):
    quad = np.asarray(panel['quads_world'][kind])
    center = quad.mean(axis=0)
    normal = np.linalg.svd(quad - center)[2][-1]
    pose = np.asarray(panel['cameras']['fit'][str(panel['anchor'])]['pose'])
    if normal @ (-pose[:, :3].T @ pose[:, 3] - center) < 0:
        normal = -normal
    tangent = quad[1] - quad[0]
    width = np.linalg.norm(tangent)
    return {'center': center, 'normal': normal, 'u_dir': tangent / width, 'v_dir': np.cross(normal, tangent / width),
            'w_len': width, 'h_len': float(np.linalg.norm(quad[3] - quad[0]))}


def screen_wide(out):
    """Requalify archived wide RGB on each booth plane, using fit anchors only."""
    panels = read(BOOTH / 'input_freeze.json')['panels']
    selection = read(combined.replay.previous.SCREEN / 'selection.json')
    panels['right']['cameras']['targeted'] = selection['right_cameras']
    handoff = read(QUALIFICATION / 'qualified_cameras.json')
    registered = {r['frame_id']: r for key in ('targeted', 'extra_wide', 'unmatched_qualified') for r in handoff[key]}
    archived = {i: Path(r['image_path']) for i, r in registered.items()}
    archived.update({int(p.stem): p for p in (BOOTH / 'revisit_rgb').glob('[0-9]*.png') if int(p.stem) not in archived})
    odom = load_odometry(REVISIT / 'odometry.csv')
    stamps = columns(odom, 'timestamp').ravel()
    xyz = columns(odom, 'x', 'y', 'z')
    rotations = Rotation.from_quat(columns(odom, 'qx', 'qy', 'qz', 'qw')).as_matrix()
    intrinsics = columns(odom, 'fx', 'fy', 'cx', 'cy')
    registrations = {}
    for i, r in registered.items():
        pose = np.asarray(r['world_to_camera'])[:3]
        rotation = pose[:, :3].T @ rotations[i].T
        registrations[i] = rotation, -pose[:, :3].T @ pose[:, 3] - rotation @ xyz[i]

    chosen, ledger = {}, []
    used = {int(i) for panel in panels.values() for i in panel['cameras']['targeted']}
    for side, panel in panels.items():
        anchor = panel['cameras']['fit'][str(panel['anchor'])]
        a_gray = load_png(anchor['image'], anchor['rgb_sha256'], cv2.IMREAD_GRAYSCALE)
        a_pose, a_k = np.asarray(anchor['pose']), np.asarray(anchor['k_opencv'])
        plane = panel_geometry(panel, 'panel')
        cfg = TARGETS[side]
        region = native(cfg['panel'] if side == 'left' else [[440, 196], [629, 197], [613, 581], [430, 596]])
        line, heading = native(cfg['line']), native(cfg['heading'])
        quad = np.asarray(panel['quads_world']['line'])
        targeted = min(np.linalg.norm(np.diff(project(quad[:2], np.asarray(r['pose']),
                                                       np.asarray(r['k_opencv']))[0], axis=0))
                       for r in panel['cameras']['targeted'].values())
        passing = {}
        for i, path in sorted(archived.items()):
            if i in used:
                continue
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            pose, k = initial_camera(i, registered, registrations, xyz, rotations, intrinsics)
            uv, z = project(quad, pose, k)
            if (z <= .05).any() or (uv < -100).any() or (uv >= np.asarray(SIZE) + 100).any():
                continue
            band = 80 if side == 'right' else 195
            fit = held_out_flow(a_gray, region, line, heading, image, k, pose, plane['center'], plane['normal'],
                                a_pose, a_k, reserve_near=True, near_pad=28, fit_band=band)
            if fit is None:
                continue
            aligned, checks = fit[:2]
            if not checks:
                continue
            uv, z = project(quad, aligned, k)
            width = float(np.linalg.norm(uv[1] - uv[0]))
            safe = bool((z > .05).all() and (uv >= 6).all() and (uv < np.asarray(SIZE)-6).all())
            move = float(np.linalg.norm(pose[:, :3].T @ pose[:, 3] - aligned[:, :3].T @ aligned[:, 3]))
            pose_pass = (checks['count'] >= 10 and checks['median'] <= .75 and checks['p90'] <= 1.5 and move <= .16)
            ok = safe and pose_pass and 60 <= width < targeted
            ledger.append({'side': side, 'frame': i, 'width_px': width, 'target_min_width_px': float(targeted),
                           'support': int(safe), 'pose_pass': int(pose_pass), 'pose_median_px': checks['median'],
                           'pose_p90_px': checks['p90'], 'shift_m': move, 'fit_band_px': band, 'eligible': int(ok)})
            if ok:
                passing[i] = {'image': str(path), 'rgb_sha256': sha(path), 'pose': aligned.tolist(),
                              'k_opencv': k.tolist(), 'width_px': width}
        pairs = [(a, b) for a in passing for b in passing if .2 <= stamps[b]-stamps[a] <= 3.8683]
        if pairs:
            # Prefer the preselected early wide return, then a wider projected line.
            a, b = max(pairs, key=lambda ab: (sum(i in (0, 48) for i in ab),
                                              sum(passing[i]['width_px'] for i in ab)))
            chosen[side] = {'frames': [a, b], 'archive_seconds': float(stamps[b] - stamps[a]),
                            'records': {str(i): passing[i] for i in (a, b)}}
        print(f'Wide {side}: {len(passing)} eligible, selected {chosen.get(side, {}).get("frames", [])}', flush=True)
    csv_rows(out / 'wide_screen.csv', ledger)
    freeze(out / 'wide.json', chosen)


def gpu_views(panel, frames):
    quad = np.asarray(panel['quads_world']['line'])
    views = {}
    for frame in frames:
        row = panel['cameras']['fit'][str(frame)]
        pose, k = np.asarray(row['pose']), np.asarray(row['k_opencv'])
        gray = load_png(row['image'], row['rgb_sha256'], cv2.IMREAD_GRAYSCALE)
        px, _ = project(quad, pose, k)
        _, crop = rectify(gray, px, 'line')
        view, k_tensor = tight.gpu_camera(row)
        views[frame] = {'pose': pose, 'k': k, 'crop_h': crop, 'quad2d': px.astype(np.float32),
                        'view_t': view, 'k_t': k_tensor}
    return views


def body_package(folder, booth, side, records, frames, holdout):
    """Fit the fixed-size planar body package on initial fit cameras only."""
    file = folder / 'body.pt'
    result = folder / 'receipt.json'
    if result.exists():
        receipt = read(result)
        matrix.check_file(file, receipt['body_sha256'])
        return torch.load(file, map_location='cuda', weights_only=True), receipt['seconds']
    folder.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    panel = booth.setup[side]
    if side == 'right':
        views, geom = combined.fg0_dev.build_aligned_dev_views(booth)
        fit_ids, val_ids = refit.FIT_DEV, refit.VAL_DEV
    else:
        geom = panel_geometry(panel)
        fit_ids, val_ids = (72, 90, 150, 2202, 2214, 2226, 2238, 2250), (78, 156, 2208, 2232, 2244, 11538)
        views = gpu_views(panel, fit_ids + val_ids)
    require(not set(views) & holdout and set(views) <= set(booth.fit), 'Body development intersects heldout or non-fit')
    quad = booth.regions[side]['line']
    center, normal, tangent = (geom[k] for k in ('center', 'normal', 'u_dir'))
    across = np.cross(normal, tangent)
    world, _, _ = ordered_grid(quad, 64, 20)
    world = np.vstack((world, (.5*(quad[0]+quad[3]) + .2*(quad[1]-quad[0])),
                       (.5*(quad[0]+quad[3]) + .8*(quad[1]-quad[0]))))
    # Interleave the two photo targets across development poses, at the same
    # calibrated plane. Positions stay fixed while scales and appearance fit.
    alias = type('RefitView', (), {})()
    alias.size = booth.size
    alias.regions = {'right': booth.regions[side]}
    targets = {}
    for i, frame in enumerate(frames):
        alias.setup = {'right': {**panel, 'cameras': {'targeted': {'939': records[str(frame)]}}}}
        selected = [f for positions in (fit_ids, val_ids) for f in positions[i::len(frames)]]
        targets.update(refit.prepare_fit_targets(alias, {f: views[f] for f in selected}, geom))
    rgb_sum = np.zeros((len(world), 3))
    for frame in frames:
        r = records[str(frame)]
        image = cv2.cvtColor(load_png(r['image'], r['rgb_sha256'], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        xy, _ = project(world, np.asarray(r['pose']), np.asarray(r['k_opencv']))
        rgb_sum += cv2.remap(image, xy[:, :1].astype('f'), xy[:, 1:].astype('f'), cv2.INTER_LINEAR)[:, 0] / 255.
    uv = (world-center) @ np.stack((tangent, across)).T
    q = Rotation.from_matrix(np.column_stack((tangent, across, normal))).as_quat()[[3, 0, 1, 2]]
    u, v = f32(uv.T)
    zeros = torch.zeros_like(u)
    sx = torch.full_like(u, np.log(.71*geom['w_len']/64))
    sy = torch.full_like(v, np.log(.71*geom['h_len']/20))
    bounds = {'c_t': f32(center), 'u_t': f32(tangent), 'v_t': f32(across), 'n_t': f32(normal),
              'base_q': f32(q), 'sz': torch.full_like(u, np.log(.0001))}
    initial = (u, v, zeros, sx, sy, zeros, torch.full_like(u, 3.), f32(rgb_sum / len(frames)), bounds)
    with patch.object(refit, 'FIT_DEV', fit_ids), patch.object(refit, 'VAL_DEV', val_ids), \
            patch.object(refit, 'init_planar_parameterization', return_value=initial):
        step, fitted, trace = refit.fit_body_1282(alias, views, targets, geom)
    torch.save({k: v.cpu() for k, v in fitted.items()}, file)
    csv_rows(folder / 'refit_trace.csv', trace)
    seconds = perf_counter()-started
    write(result, {'frames': frames, 'fit_dev': fit_ids, 'validation_dev': val_ids, 'selected_step': step,
                   'body_sha256': sha(file), 'seconds': seconds})
    return fitted, seconds


def make_photo_sample(booth, side, record, key):
    image = load_png(record['image'], record['rgb_sha256'], cv2.IMREAD_COLOR)
    pose, k = np.asarray(record['pose']), np.asarray(record['k_opencv'])
    mask = project_mask(booth.size, pose, k, [booth.regions[side][key]])
    mask = cv2.dilate(mask, np.ones((11, 11), np.uint8))
    inner = cv2.erode(mask, np.ones((11, 11), np.uint8))
    require(int(inner.sum()) > 20, 'Extra-slot mask is empty')
    x, y, w, h = cv2.boundingRect(mask)
    bounds = np.s_[max(y-5, 0):y+h+5, max(x-5, 0):x+w+5]
    rgb = f32(cv2.cvtColor(image[bounds], cv2.COLOR_BGR2RGB))[None] / 255.
    return (*tight.gpu_camera(record), rgb, (bounds, torch.from_numpy(mask[bounds] > 0).cuda(),
                                            torch.from_numpy(inner[bounds] > 0).cuda()))


@torch.no_grad()
def install_body(params, opt, rows, values, suppressed):
    require(len(rows) == refit.BODY_ROWS and not torch.isin(rows, suppressed).any(), 'Invalid body allocation')
    for key, p in params.items():
        if key == 'shN':
            p[rows] = 0
        else:
            p[rows] = values[key]
        changed = rows
        if key == 'opacities':
            p[suppressed] = np.log(1e-7 / (1-1e-7))
            changed = torch.cat((rows, suppressed))
        for moment in ('exp_avg', 'exp_avg_sq'):
            opt[key].state[p][moment][changed] = 0


class BodyAppearanceAdam(tight.PhotoAdam):
    """Conservative photo refinements of the refit RGB and alpha only."""

    @torch.no_grad()
    def step(self, params, active, step):
        fields = {key: params[key] for key in ('sh0', 'opacities')}
        rows = self.rows[active]
        old = {key: p[rows] for key, p in fields.items()}
        super().step(fields, active, step)
        for key, p in fields.items():
            p[rows] = old[key].lerp(p[rows], .15)


def retain_archived(out, seed, folder, case, schedule, final, ver, dev_ver):
    arm, frames = ('original', []) if case == 'AA' else ('photos', [913, 939])
    trained = combined.OUTPUT / f'seed{seed}' / arm
    scored = FINAL / f'seed{seed}' / arm
    receipt = read(matrix.check_file(trained / 'receipt.json', dev_ver[f'seed{seed}/{arm}/receipt.json']))
    model = matrix.check_file(trained / 'model.pt', final['endpoint_sha256'][f'{seed}/{arm}'])
    updates = matrix.check_file(trained / 'updates.csv', receipt['artifacts']['updates.csv'])
    matrix.verify_timeline(read_csv(updates), schedule, frames, 1601)
    files = {'updates.csv': updates}
    for name in ('detail.csv', 'room.csv'):
        files[name] = matrix.check_file(scored / name, ver[f'seed{seed}/{arm}/{name}'])
    folder.mkdir(parents=True, exist_ok=True)
    for name, src in files.items():
        copyfile(src, folder / name)
    charged = float(receipt['seconds'])
    if frames:
        charged += final['archive_seconds'] + final['refit_seconds']
    write(folder / 'receipt.json', {'seed': seed, 'case': case, 'archive_model': str(model), 'model_sha256': sha(model),
           'frames': frames, 'start_sha256': receipt['shared_start_sha256'], 'charged_seconds': charged,
           'archive_seconds': final['archive_seconds'] if frames else 0., 'gaussians': matrix.CAP,
           'sha256': {key: sha(folder / key) for key in files}})


def retain_entries(params, opt, protected):
    return [(tensor, protected, tensor[protected].detach()) for key, p in params.items()
            for tensor in (p, opt[key].state[p]['exp_avg'], opt[key].state[p]['exp_avg_sq'])]


def replay_branch(folder, seed, case, booth, schedule, start, reserved, locked, wall_masks, frames, samples,
                  fitted=None, suppressed=None, split_rows=None, capture=0., refit_seconds=0., contrast=None,
                  heading_source=None):
    folder.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    params, opt, _ = restore(start, np.random.default_rng(seed))
    side = 'left' if case[0] != 'A' else 'right'
    right_body = reserved['right'][:refit.BODY_ROWS]
    right_heading = case in ('AD', 'AE')
    body = reserved[side][:refit.BODY_ROWS]
    active = reserved[side] if right_heading else body
    if fitted is not None:
        install_body(params, opt, body, fitted, suppressed)
        locked = torch.unique(torch.cat((locked, suppressed, body)))
    if heading_source is not None:
        index = reserved['right'][refit.BODY_ROWS:]
        image = cv2.cvtColor(load_png(heading_source['image'], heading_source['rgb_sha256'], cv2.IMREAD_COLOR),
                             cv2.COLOR_BGR2RGB)
        xy, z = project(params['means'][index].detach().cpu().numpy(), np.asarray(heading_source['pose']),
                        np.asarray(heading_source['k_opencv']))
        require((z > .05).all() and (xy >= 0).all() and (xy < np.asarray(booth.size)-1).all(),
                'Wide source does not cover the reserved heading')
        rgb = cv2.remap(image, xy[:, :1].astype('f'), xy[:, 1:].astype('f'), cv2.INTER_LINEAR)[:, 0]
        with torch.no_grad():
            params['sh0'][index] = ((f32(rgb) / 255. - .5) / refit.SH_DC)[:, None]
    if split_rows:
        matrix.install_split(params, opt, *split_rows)
    protect = retain_entries(params, opt, torch.unique(torch.cat((right_body, locked))))
    photo = (tight.PhotoAdam if right_heading else BodyAppearanceAdam)(params, active) if frames else None
    key = 'heading' if right_heading else 'line'
    slab = tight.TextSlab(booth.regions[side][key])
    original_protect = protect
    if frames and not right_heading:
        # Restore from the start-of-slot state on original updates so any
        # photo-driven body appearance already earned persists.
        original_protect = [entry for entry in protect if entry[0] is not params['sh0'] and
                            entry[0] is not params['opacities']]
    rows, checks = [], []
    rowlock = combined.previous.base.RowLock
    with patch.object(combined.previous, 'WALL_WEIGHT', .25):
        for step, (role, frame) in enumerate(tight.schedule_events(schedule, frames, matrix.PROTOCOL), 1601):
            weighted = role == 'core_original' and frame in wall_masks
            if role == 'extra_targeted':
                loss, proof = tight.photo_update(step, params, opt, photo, (slab, slab), samples[frame], booth.size)
                if contrast is not None:
                    dev, bounds = contrast
                    observed = combined.previous.contrasts(params, dev, booth.size)
                    proof['body_contrast_in_original_range'] = int(all(bounds[0] <= v <= bounds[1] for v in observed))
                    proof['min_body_contrast'], proof['max_body_contrast'] = min(observed), max(observed)
                checks.append({'frame': frame, **proof})
            else:
                slots = original_protect
                if frames and not right_heading:
                    slots = slots + rowlock.snapshot([(p, idx) for p, idx, _ in protect
                                                     if p is params['sh0'] or p is params['opacities']])
                loss = (combined.previous.wall_update(step, params, opt, booth, frame, wall_masks[frame])
                        if weighted else update(step, params, opt, booth.fit_sample(frame), booth.size))
                rowlock.restore(slots)
                require(rowlock.equal(slots), f'Protected original state changed at {step}')
            rows.append({'step': step, 'role': role, 'frame': frame, 'loss': loss, 'wall_emphasized': int(weighted)})
    matrix.verify_timeline(rows, schedule, frames, 1601)
    require(np.isfinite([r['loss'] for r in rows]).all(), 'Non-finite replay loss')
    csv_rows(folder / 'updates.csv', rows)
    if checks:
        csv_rows(folder / 'photo_checks.csv', checks)
    torch.save({key: p.detach().cpu() for key, p in params.items()}, folder / 'model.pt')
    elapsed = perf_counter() - started
    matrix.score_endpoint(folder, booth, params)
    write(folder / 'receipt.json', {'seed': seed, 'case': case, 'frames': frames, 'archive_seconds': capture,
          'start_sha256': sha(start), 'gaussians': matrix.CAP, 'replay_seconds': elapsed,
          'charged_seconds': elapsed + capture + refit_seconds, 'refit_seconds': refit_seconds,
          'split': {'parent_ids': split_rows[0].tolist(), 'donor_ids': split_rows[1].tolist()} if split_rows else {},
          'suppressed_rows': suppressed.tolist() if suppressed is not None else [],
          'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
          'sha256': {p.name: sha(p) for p in folder.iterdir() if p.is_file()}})
    print(f'booth {seed}/{case} complete in {elapsed:.1f}s, charged {elapsed + capture + refit_seconds:.1f}s', flush=True)


def booth_matrix(out):
    final = read(FINAL / 'final_protocol.json')
    dev_ver = read(matrix.check_file(combined.OUTPUT / 'verification.json', final['dev_verification_sha256']))['sha256']
    ver = read(FINAL / 'verification.json')['sha256']
    booth, right_photos, _, _, dev, _, holdout = combined.trials.setup(out, 'text')
    wide = read(out / 'wide.json')
    require(set(wide) == set(SIDES), 'Missing a pose-qualified wide package')
    recipe = read(matrix.check_file(combined.OUTPUT / 'protected_protocol.json', final['dev_protocol_sha256']))
    wall_recipe = read(combined.previous.OUTPUT / 'wall/protected_protocol.json')
    freeze(out / 'matrix_protocol.json', {**matrix.PROTOCOL, 'cases': list(matrix.CASES), 'panels': list(SIDES),
           'heldout_room_frames': sorted(booth.room), 'final_recipe_sha256': sha(FINAL / 'final_protocol.json'),
           'wide_sha256': sha(out / 'wide.json'), 'left_frames': [920, 968],
           'wall_weight': .25, 'scope': 'single-panel interventions from shared Stage 4 warm state',
           'wide_recipe': 'same body/heading scope as targeted per panel, replacing RGB with qualified wide sources',
           'left_recipe': 'multi-angle coplanar body refit with constrained geometry during photo replay'})
    packages = {}
    for side, action in [('left', 'C'), ('left', 'E'), ('right', 'E')]:
        if action == 'E' and side not in wide:
            continue
        panel = booth.setup[side]
        if action == 'C':
            frames, records = panel['roles']['targeted'], panel['cameras']['targeted']
            charge = final['archive_seconds']
        else:
            frames, records, charge = (wide[side][key] for key in ('frames', 'records', 'archive_seconds'))
        right_wide = side == 'right'
        fit_frames = [max(frames, key=lambda i: records[str(i)]['width_px'])] if right_wide else frames
        directory = 'right_E_matched_refit' if right_wide else f'{side}_{action}_refit'
        fitted, fit_s = body_package(out / directory, booth, side, records, fit_frames, holdout)
        samples = {i: make_photo_sample(booth, side, records[str(i)], 'heading' if right_wide else 'line') for i in frames}
        packages[side, action] = (frames, fitted, charge, fit_s, samples, records[str(fit_frames[0])] if right_wide else None)
    for seed in final['seeds']:
        folder = out / f'seed{seed}'
        src = combined.OUTPUT / f'seed{seed}'
        paths = tight.source_paths(seed)
        schedule = read(paths['schedule'])
        require(not set(schedule['core'] + schedule['extra']) & holdout, 'Booth schedule includes held-out camera')
        reserved_receipt = read(paths['start'].parent / 'receipt.json')
        matrix.check_file(paths['start'], reserved_receipt['state_sha256'])
        inputs = {name: matrix.check_file(src / f'starts/{name}_start.pt',
                  dev_ver[f'seed{seed}/starts/{name}_start.pt']) for name in ('orig', 'photo')}
        with np.load(matrix.check_file(paths['allocation'], reserved_receipt['allocation_sha256'])) as blob:
            reserved = {s: torch.from_numpy(blob[s].copy()).cuda() for s in SIDES}
            rank = blob['remaining_rank'].copy()
        fg0 = torch.as_tensor(recipe['fg0_rows'][str(seed)], device='cuda')
        masks = combined.previous.masks(booth, wall_recipe['inputs'][str(seed)]['weighted_shared_frames'])
        initial, opt, _ = restore(inputs['orig'], np.random.default_rng(seed))
        left_views = gpu_views(booth.setup['left'], (72, 90, 150, 2202, 2214, 2226, 2238, 2250))
        left_geom = panel_geometry(booth.setup['left'])
        model = {**initial, 'means': initial['means'].detach().clone()}
        model['means'][reserved['left'][:refit.BODY_ROWS]] = packages['left', 'C'][1]['means']
        excluded = set(fg0.tolist() + reserved['left'].tolist() + reserved['right'].tolist())
        left_suppressed = set(refit.select_ov_sort_rows(model, reserved['left'].cpu().numpy(), left_views,
                                                       left_geom, booth.size)) - excluded
        del model
        excluded.update(left_suppressed)
        available = ~np.isin(np.arange(matrix.CAP), list(excluded))
        # A split may replace one of the protected contributors as its
        # declared intervention. Its replacement inherits the row lock.
        parent_excluded = set(reserved['left'].tolist() + reserved['right'].tolist()) | left_suppressed
        parent_excluded.update(recipe['ov_sort_by_seed'][str(seed)])
        parent_allowed = ~np.isin(np.arange(matrix.CAP), list(parent_excluded))
        split_alloc = {}
        for side in SIDES:
            support = []
            for frame in booth.setup[side]['roles']['fit'][:5]:
                row = booth.setup[side]['cameras']['fit'][str(frame)]
                mask = project_mask(booth.size, np.asarray(row['pose']), np.asarray(row['k_opencv']),
                                    [booth.regions[side][key] for key in ('line', 'heading')])
                support.append(((*tight.gpu_camera(row), None, None), booth.size, torch.from_numpy(mask > 0).cuda()))
            print(f'Ranking booth split parents for {seed}/{side}', flush=True)
            parents = matrix.rank_parents(initial, support, parent_allowed, matrix.SPLITS)
            donors = rank[available[rank] & ~np.isin(rank, parents)][:matrix.SPLITS]
            split_alloc[side] = parents, donors
        del initial, opt
        for case in matrix.CASES:
            arm_dir = folder / case
            if (arm_dir / 'receipt.json').is_file():
                continue
            if case in ('AA', 'AC'):
                retain_archived(out, seed, arm_dir, case, schedule, final, ver, dev_ver)
                continue
            side = 'left' if case[0] != 'A' else 'right'
            action = case[SIDES.index(side)]
            split_rows = split_alloc[side] if action in 'BD' else None
            kwargs = {'split_rows': split_rows}
            if case == 'AD':
                frames = [913, 939]
                samples = {i: right_photos['right', i] for i in frames}
                kwargs.update(capture=final['archive_seconds'], refit_seconds=final['refit_seconds'],
                              contrast=(dev, recipe['bounds_by_seed'][str(seed)]))
            elif action in 'CDE':
                selected = packages.get((side, 'C' if action == 'D' else action))
                if selected is None:
                    continue
                frames, fitted, capture, refit_s, samples, heading_source = selected
                suppressed = torch.as_tensor(sorted(left_suppressed), device='cuda', dtype=torch.long) if side == 'left' else fg0[:0]
                kwargs.update(fitted=fitted, suppressed=suppressed, capture=capture, refit_seconds=refit_s,
                              heading_source=heading_source)
            else:
                frames, samples = [], {}
            start = inputs['photo' if case in ('AD', 'AE') else 'orig']
            replay_branch(arm_dir, seed, case, booth, schedule, start, reserved, fg0, masks, frames, samples, **kwargs)
    matrix.aggregate(out, SIDES)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--screen-wide', action='store_true')
    cv2.setNumThreads(2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.screen_wide:
        screen_wide(args.output)
    else:
        booth_matrix(args.output)
