"""Replay the five Stage 5 arms on two labels in the independent Counter room."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pycolmap
import torch
from scipy.spatial import cKDTree

import measure_split_or_rescan_stage5_features as features
import run_split_or_rescan_stage5_matrix as matrix
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_text_freeze import schedule_events
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, f32, optimizers_for, render, restore, save_state, update
from score_split_or_rescan_stage2 import centered_crop, cer
from score_split_or_rescan_stage3 import crop_score, psnr, room_mask
from screen_split_or_rescan_stage5_third_room import COUNTER, COUNTER_IMAGES, OUT as SCREEN, transcript


OUT = matrix.ROOT / 'stage5_counter_matrix_20261201'
WARM = 1601
NAMES = ('carton', 'jar')
NATIVE = (1558, 1038)
SIZE = (779, 519)
# Roles refer to sorted COLMAP image names. Close photos and wider controls
# come from the same archive and are removed from the initial fit.
ROLES = {
    'carton': {'targeted': [93, 97], 'wide': [127, 134], 'score': [105, 116]},
    'jar': {'targeted': [57, 60], 'wide': [70, 71], 'score': [55, 66]},
}


def mask_from_quad(quad, size, pad):
    mask = np.zeros(size[::-1], np.uint8)
    cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 1)
    return cv2.dilate(mask, np.ones((2*pad+1, 2*pad+1), np.uint8)) if pad else mask


def sort_fit(rng, frames, count):
    return np.concatenate([rng.permutation(frames) for _ in range((count+len(frames)-1)//len(frames))])[:count]


def adjusted_k(k, factor):
    out = k.copy()
    out[:2] *= factor
    return out


class CounterRoom:
    def __init__(self, out):
        self.out = out
        self.recon = pycolmap.Reconstruction(str(COUNTER / 'sparse/0'))
        self.image_ids = {image.name: idx for idx, image in self.recon.images.items()}
        self.cams = [self.recon.images[self.image_ids[p.name]] for p in COUNTER_IMAGES]
        self.poses = np.asarray([cam.cam_from_world().matrix() for cam in self.cams])
        self.k = self.cams[0].camera.calibration_matrix()
        last_row = np.broadcast_to([0.,0.,0.,1.], (len(self.poses),1,4))
        self.pose4 = np.concatenate((self.poses,last_row),axis=1)
        self.view_t = f32(self.pose4)
        self.native_t, self.fit_k = f32(self.k), f32(adjusted_k(self.k, .5))
        self.size = SIZE
        self.screen = {name: {r['frame']: r for r in records} for name, records in
                       read(SCREEN / 'counter/screen.json').items()}
        packages = [f for side in ROLES.values() for ids in side.values() for f in ids]
        matrix.require(len(set(packages)) == len(packages), 'Photo and score roles overlap')
        for side, roles in ROLES.items():
            for role, frames in roles.items():
                for f in frames:
                    record = self.screen[side][f]
                    matrix.check_file(COUNTER_IMAGES[f], record['image_sha256'])
                    matrix.require(record['exact'] == 1 and record['p90_px'] <= 1.35,
                                   f'Unqualified source {side}/{role}/{f}: {record}')
            matrix.require(min(self.screen[side][i]['width_px'] for i in roles['targeted']) >
                           1.10*max(self.screen[side][i]['width_px'] for i in roles['wide']),
                           f'Insufficient targeted sampling separation on {side}')
        self.room = sorted(set(range(0, len(self.cams), 8)) - set(packages) - {56} |
                           {f for roles in ROLES.values() for f in roles['score']})
        reserve = set(packages) | set(self.room)
        # Reserve all high-sampling candidate text frames, keeping close views
        # out of the initial fit and sampling each text target at its own scale.
        for side, roles in ROLES.items():
            if side == 'jar':
                continue
            limit = .88 * min(self.screen[side][f]['width_px'] for f in roles['targeted'])
            reserve |= {f for f, row in self.screen[side].items() if row['width_px'] > limit}
        self.fit = sorted(set(range(len(self.cams))) - reserve)
        self.visible = {s: [f for f in self.fit if f in self.screen[s]] for s in NAMES}
        matrix.require(all(len(frames) >= 4 for frames in self.visible.values()), 'Insufficient initial label views')
        self.quads = {side: self.triangulate(side) for side in NAMES}
        self.room_masks = {f: torch.from_numpy(np.logical_and.reduce(
            [room_mask(SIZE, self.poses[f], adjusted_k(self.k, .5)-np.array([[0,0,.5],[0,0,.5],[0,0,0]]), quad)
             for quad in self.quads.values()])).cuda() for f in self.room}
        self.support = {s: [((self.view_t[f], self.fit_k, None, None), self.size,
                             torch.from_numpy(mask_from_quad(self.quad(s, f)*.5, SIZE, 3)>0).cuda())
                            for f in self.fit_views(s)[:5]] for s in NAMES}
        self.images = {f: torch.from_numpy(cv2.resize(self.rgb(f), SIZE, interpolation=cv2.INTER_AREA)).cuda()
                       for f in set(self.fit) | set(self.room)}

    def rgb(self, frame):
        return cv2.cvtColor(cv2.imread(str(COUNTER_IMAGES[frame])), cv2.COLOR_BGR2RGB)

    def quad(self, side, frame):
        return np.asarray(self.screen[side][frame]['quad'])

    def fit_views(self, side):
        return sorted(self.visible[side], key=lambda f: -self.screen[side][f]['width_px'])

    def triangulate(self, side):
        fit = [f for f in self.fit_views(side) if self.screen[side][f]['p90_px'] <= 1.25]
        matrix.require(len(fit) >= 4, f'Too few calibrated initial {side} cameras')
        k = self.k.copy()
        k[:2, 2] -= .5
        p = k @ self.poses[fit]
        uv = np.stack([self.quad(side, f) for f in fit])
        rows = uv[..., None] * p[:, None, 2:3] - p[:, None, :2]
        world = np.linalg.svd(rows.transpose(1, 0, 2, 3).reshape(4, -1, 4))[2][:, -1]
        xyz = world[:, :3]/world[:, 3:]
        xyz1 = np.column_stack((xyz, np.ones(4)))
        reproj = (k @ self.poses) @ xyz1.T
        actual = reproj[:, :2] / reproj[:, 2:3]
        selected = fit + [i for frames in ROLES[side].values() for i in frames]
        errors = {f: float(np.median(np.linalg.norm(actual[f].T-self.quad(side, f), axis=1))) for f in selected}
        print(f'{side} calibration median by frame: {errors}', flush=True)
        matrix.require(max(errors[i] for i in ROLES[side]['targeted']+ROLES[side]['wide']) <= 8.,
                       f'Archived camera registration disagrees with {side} photo crops')
        write(self.out / f'{side}_pose.json', {'quad_world': xyz.tolist(), 'median_2d_error_by_frame': errors})
        return xyz

    def fit_sample(self, frame):
        return self.view_t[frame], self.fit_k, self.images[frame][None].float()/255., None

    def photo_sample(self, side, frame):
        quad = self.quad(side, frame)
        x, y, w, h = cv2.boundingRect(quad.astype(np.float32))
        x0, y0 = max(0, x-18), max(0, y-18)
        x1, y1 = min(NATIVE[0], x+w+18), min(NATIVE[1], y+h+18)
        size = (x1-x0, y1-y0)
        k = self.k.copy()
        k[:2, 2] -= [x0, y0]
        mask = mask_from_quad(quad-[x0,y0], size, 7)
        inner = cv2.erode(mask, np.ones((11,11), np.uint8))
        rgb = f32(self.rgb(frame)[y0:y1,x0:x1])[None] / 255.
        return (self.view_t[frame], f32(k), rgb,
                (np.s_[:,:], torch.from_numpy(mask>0).cuda(), torch.from_numpy(inner>0).cuda())), size

    @torch.no_grad()
    def detail(self, folder, params, horizon):
        scores = []
        for side in NAMES:
            for frame in ROLES[side]['score']:
                row = self.screen[side][frame]
                (pose, k, _, _), size = self.photo_sample(side, frame)
                prediction, _, _ = render(params, pose, k, size)
                g = cv2.cvtColor((prediction[0].clamp(0,1)*255).round().byte().cpu().numpy(), cv2.COLOR_RGB2GRAY)
                origin = (self.native_t[:2, 2] - k[:2, 2]).cpu().numpy()
                shift = np.eye(3)
                shift[:2, 2] = origin
                dims = tuple(row['crop_size'])
                patch = centered_crop(g, np.asarray(row['crop_h']) @ shift, dims)
                source = SCREEN / 'counter' / f'{side}_{frame:03}.png'
                ref = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
                path = folder / f'{side}_{frame:03}.png'
                cv2.imwrite(str(path), patch)
                metrics = crop_score(path, ref, np.ones(dims[::-1], bool), row['answer'])
                if side == 'jar':
                    raw = transcript(patch, bright=True)
                    metrics.update(ocr_raw=raw, ocr_exact=int(raw==row['answer']),cer=cer(raw,row['answer']))
                scores.append({'side': side, 'frame': frame, 'text': 'line', 'answer': row['answer'],
                               'horizon': horizon, 'reference_sha256': sha(source), 'render': str(path),
                               **metrics})
        return scores

    @torch.no_grad()
    def room_score(self, params, folder):
        results = []
        for frame, mask in self.room_masks.items():
            pose, k, rgb, _ = self.fit_sample(frame)
            prediction, _, _ = render(params, pose, k, self.size)
            error = (prediction[0].clamp(0,1)-rgb[0]).square().mean(dim=-1)
            results.append({'frame': frame, 'off_target_psnr_db': psnr(float(error[mask].mean())),
                            'full_view_psnr_db': psnr(float(error.mean())), 'valid_pixels': int(mask.sum())})
        return results


def initial_points(room):
    initial_ids = {room.cams[f].image_id for f in room.fit}
    xyz, rgb = [], []
    # Each retained SfM point has only initial-fit observations. Shared camera
    # calibration is allowed, but no excluded RGB samples initialize appearance.
    for p in room.recon.points3D.values():
        if p.error <= 2. and all(e.image_id in initial_ids for e in p.track.elements):
            xyz.append(p.xyz)
            rgb.append(p.color)
    xyz, rgb = np.asarray(xyz), np.asarray(rgb)
    matrix.require(len(xyz) >= 10000, 'Initial-fit points have inadequate coverage')
    keep = np.linalg.norm(xyz-np.median(xyz,axis=0),axis=1) < 18.
    xyz, rgb = xyz[keep], rgb[keep]
    distances, _ = cKDTree(xyz).query(xyz, k=4)
    scales = np.sqrt(np.mean(distances[:,1:]**2,axis=1)).clip(.0015,.15)
    return xyz, rgb/255., scales


def warm(room, seed, folder, initial):
    folder.mkdir(exist_ok=True, parents=True)
    state = folder / 'state.pt'
    receipt = folder / 'warm.json'
    if receipt.exists():
        return matrix.check_file(state, read(receipt)['checkpoint_sha256'])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    xyz, rgb, scales = initial
    count = matrix.CAP
    ids = np.r_[rng.permutation(len(xyz))[:count], rng.choice(len(xyz), max(count-len(xyz),0))]
    points = xyz[ids].copy()
    if len(xyz) < count:
        points[len(xyz):] += rng.normal(0,.22,(count-len(xyz),3))*scales[ids[len(xyz):],None]
    params = torch.nn.ParameterDict({'means': f32(points),
        'scales': f32(np.repeat(np.log(scales[ids, None]*.75),3,axis=1)),
        'quats': f32(np.tile([1.,0.,0.,0.], (count,1))), 'opacities': f32(np.full(count,-1.1)),
        'sh0': f32(((rgb[ids]-.5)/.28209479177387814)[:,None]), 'shN': f32(np.zeros((count,0,3)))})
    opt = optimizers_for(params)
    sequence = sort_fit(rng, room.fit, WARM)
    events = []
    started = perf_counter()
    for i, frame in enumerate(sequence):
        events.append({'step': i, 'frame': int(frame), 'loss': update(i, params, opt, room.fit_sample(int(frame)), SIZE)})
        if (i+1)%400 == 0:
            print(f'Counter {seed} warm {i+1}/{WARM}', flush=True)
    save_state(state, params, opt, {}, rng, WARM-1)
    csv_rows(folder / 'warm.csv', events)
    write(receipt, {'checkpoint_sha256': sha(state), 'initial_unique_points': len(xyz),
                    'seconds': perf_counter()-started, 'gaussians': count, 'schedule_sha256': sha(folder/'warm.csv')})
    return state


def measure(room, state, seed, params):
    answer = []
    for side in NAMES:
        started = perf_counter()
        basis = room.quads[side].mean(axis=0)
        unique, distinct = [], []
        for frame in room.fit_views(side):
            pose = room.poses[frame]
            direction = -pose[:, :3].T @ pose[:, 3]-basis
            direction /= np.linalg.norm(direction)
            if all(direction @ prior < np.cos(np.deg2rad(10)) for prior in distinct):
                distinct.append(direction)
                unique.append(frame)
        observations = []
        hashes = {}
        for frame in (unique+[i for i in room.fit_views(side) if i not in unique])[:6]:
            image = room.images[frame].cpu().numpy()
            hashes[str(frame)] = sha(COUNTER_IMAGES[frame])
            result = features.measure_view(params, room.pose4[frame], room.fit_k.cpu().numpy(), image,
                                           (room.quad(side, frame)+.5)*.5-.5, None)
            if result:
                observations.append({'frame': frame, **result})
        answer.append({'recipe': 'matched', 'session': 'counter', 'artifact': side, 'seed': seed, 'roi': 'package_label',
                       'best_width_fraction': max(room.screen[side][f]['width_px'] for f in room.visible[side])/NATIVE[0],
                       'visible_directions': len(distinct), 'checkpoint_sha256': sha(state),
                       **{key: features.avg(observations,key) for key in
                          ('stroke_px','sharpness','footprint_over_stroke','large_weight_share','residual')},
                       'per_view': observations, 'initial_rgb_sha256': hashes,
                       'feature_seconds': perf_counter()-started})
    return answer


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    room = CounterRoom(out)
    protocol = {**matrix.PROTOCOL, 'cases': list(matrix.CASES), 'panels': list(NAMES), 'seeds': list(matrix.SEEDS),
                'roles': ROLES, 'fit': room.fit, 'room': room.room, 'size': list(SIZE), 'warm': WARM,
                'native_photo_crop_updates': True, 'capture_seconds': None, 'capture_budget_verified': False,
                'source_manifest_sha256': sha(COUNTER/'dataset_manifest.json'),
                'screen_sha256': sha(SCREEN/'counter/screen.json'), 'runner_sha256': sha(Path(__file__))}
    freeze(out/'protocol.json',protocol)
    points = initial_points(room)
    photo = {(side, frame): room.photo_sample(side, frame) for side, roles in ROLES.items()
             for role in ('targeted','wide') for frame in roles[role]}
    for seed in matrix.SEEDS:
        root = out / f'seed{seed}'
        state = warm(room, seed, root, points)
        digest = sha(state)
        rng = np.random.default_rng(seed+500)
        ordered = sort_fit(rng, room.fit, 1100).tolist()
        schedule = {'core': ordered[:1000], 'extra': ordered[1000:]}
        freeze(root/'schedule.json',schedule)
        p, opt, _ = restore(state,rng)
        write(root/'features.json',measure(room,state,seed,p))
        donor_rank = (p['opacities'].sigmoid()*p['scales'].exp().amax(dim=1).square()).detach().cpu().numpy().argsort()
        parents = {side: matrix.rank_parents(p, room.support[side], np.ones(matrix.CAP,bool),matrix.SPLITS)
                   for side in NAMES}
        donors = {side: donor_rank[~np.isin(donor_rank, rows)][:matrix.SPLITS] for side,rows in parents.items()}
        del p,opt
        for case in matrix.CASES:
            arm = root / case
            done = arm / 'receipt.json'
            if done.exists():
                continue
            arm.mkdir(exist_ok=True)
            side = NAMES[0] if case[1] == 'A' else NAMES[1]
            action = case[NAMES.index(side)]
            frames = ROLES[side]['wide' if action == 'E' else 'targeted'] if action in 'CDE' else []
            started = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            params,opt,_ = restore(state,rng)
            split = action in 'BD'
            if split:
                matrix.install_split(params,opt,parents[side],donors[side])
            events = []
            for step,(role,frame) in enumerate(schedule_events(schedule,frames,matrix.PROTOCOL),WARM):
                sample,size = photo[side,frame] if role == 'extra_targeted' else (room.fit_sample(frame),SIZE)
                events.append({'step':step,'role':role,'frame':frame,'loss':update(step,params,opt,sample,size)})
            matrix.verify_timeline(events,schedule,frames,WARM)
            matrix.require(np.isfinite([e['loss'] for e in events]).all(), 'Nonfinite replay')
            seconds = perf_counter()-started
            csv_rows(arm/'updates.csv',events)
            torch.save({key:value.detach().cpu() for key,value in params.items()},arm/'model.pt')
            matrix.score_endpoint(arm,room,params)
            write(done,{'seed':seed,'case':case,'start_sha256':digest,'gaussians':matrix.CAP,'frames':frames,
                        'capture': {'archive_seconds': None, 'source': 'archived unordered RGB pool'},
                        'charged_seconds':seconds, 'replay_seconds':seconds,
                        'split': {'parent_ids':parents[side].tolist(),'donor_ids':donors[side].tolist()} if split else {},
                        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                        'sha256':{p.name:sha(p) for p in arm.iterdir() if p.is_file()}})
            print(f'Counter {seed}/{case}: {seconds:.1f} s',flush=True)
            del params,opt
    matrix.aggregate(out,NAMES)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.preflight:
        OUT.mkdir(parents=True, exist_ok=True)
        room = CounterRoom(OUT)
        print('Room views', room.room, 'Fit label views', room.visible, flush=True)
    else:
        run(OUT)
