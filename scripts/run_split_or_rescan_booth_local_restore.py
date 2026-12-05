"""Find local compositing restorations in protected booth endpoints, with zero updates."""

from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

import run_split_or_rescan_booth_protected_replay as protected
from register_split_or_rescan_stage2 import read, sha, transform, write
from run_split_or_rescan_booth_body_fit import body_state, full_patch, isolated_score, score_patch
from run_split_or_rescan_stage3 import csv_rows, render
from score_split_or_rescan_booth_joint import require
from score_split_or_rescan_stage2 import cer, ocr
from score_split_or_rescan_stage3 import read_csv, rgb_digest


REPLAY = protected.replay
OUTPUT = protected.OUTPUT.with_name('stage4_booth_right_local_restore_20261201')
PLANE_MARGIN = .002
FIELDS = {'geometry': ('means', 'quats', 'scales'), 'opacity': ('opacities',),
          'color': ('sh0', 'shN')}


def footprint_ids(params, dev, size):
    selected = set()
    for camera in dev.values():
        _, _, meta = render(params, camera['view'], camera['k'], size)
        width, height = camera['size']
        quad = transform(np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]]),
                         np.linalg.inv(camera['crop_h'])).astype(np.float32)
        xy = meta['means2d'].cpu().numpy()
        radii = meta['radii'].cpu().numpy() + 1
        ids = meta['gaussian_ids'].cpu().numpy()
        overlap = ((xy + radii >= quad.min(0)) & (xy - radii <= quad.max(0))).all(1)
        for i in np.flatnonzero(overlap):
            x0, y0 = xy[i] - radii[i]
            x1, y1 = xy[i] + radii[i]
            rect = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            if cv2.intersectConvexConvex(rect, quad)[0] > 0:
                selected.add(int(ids[i]))
    return selected


def local_groups(endpoint, frozen, body, dev, size):
    current = footprint_ids(endpoint, dev, size)
    start = footprint_ids(frozen, dev, size)
    changed = torch.zeros(len(endpoint['means']), device='cuda', dtype=torch.bool)
    for key in endpoint:
        different = (endpoint[key] != frozen[key]).reshape(len(changed), -1)
        changed |= different.any(dim=1)
    changed = set(changed.nonzero().flatten().tolist())
    local = sorted(((current | start) & changed) - set(body.tolist()))
    camera = next(iter(dev.values()))
    pose, center, normal = camera['pose'], camera['center'], camera['normal']
    origin = -pose[:, 3] @ pose[:, :3]
    normal = normal * np.sign((origin - center) @ normal)
    endpoint_z, frozen_z = [(p['means'][local].cpu().numpy() - center) @ normal
                            for p in (endpoint, frozen)]
    groups = {'all_local': local,
              'endpoint_only_overlap': sorted(set(local) & (current - start)),
              'frozen_only_overlap': sorted(set(local) & (start - current)),
              'both_overlap': sorted(set(local) & start & current)}
    depth = np.maximum(endpoint_z, frozen_z)
    groups.update(front=np.asarray(local)[depth > PLANE_MARGIN].tolist(),
                  near=np.asarray(local)[abs(depth) <= PLANE_MARGIN].tolist(),
                  rear=np.asarray(local)[depth < -PLANE_MARGIN].tolist())
    depth_by_id = dict(zip(local, map(float, depth)))
    return groups, depth_by_id


def restore_rows(endpoint, frozen, ids, fields=None):
    keys = endpoint.keys() if fields is None else fields
    index = torch.tensor(ids, dtype=torch.long, device='cuda')
    params = dict(endpoint)
    for key in keys:
        params[key] = endpoint[key].index_copy(0, index, frozen[key][index])
    return params


class CropSearch:
    def __init__(self, endpoint, frozen, dev, size):
        self.endpoint, self.frozen, self.dev, self.size = endpoint, frozen, dev, size
        self.cache, self.trials, self.ocr_cache = {}, {}, {}

    def assess(self, ids, label):
        ids = tuple(sorted(ids))
        if ids not in self.cache:
            params = restore_rows(self.endpoint, self.frozen, ids) if ids else self.endpoint
            results = {}
            for frame, camera in self.dev.items():
                gray = cv2.cvtColor(full_patch(params, camera, self.size), cv2.COLOR_RGB2GRAY)
                hash_key = rgb_digest(gray)
                if hash_key not in self.ocr_cache:
                    self.ocr_cache[hash_key] = ocr(gray)
                results[frame] = self.ocr_cache[hash_key]
            self.cache[ids] = results
        self.trials[label] = ids
        return self.cache[ids]

    def quality(self, results, anchors):
        exact = {frame for frame, raw in results.items() if raw == self.dev[frame]['ref']['answer']}
        return (len(exact & anchors), len(exact))

    def minimize(self, start, quality, anchors, depth):
        candidate = sorted(start, key=depth.__getitem__, reverse=True)
        parts = 2
        while len(candidate) > 1:
            blocks = [block.tolist() for block in np.array_split(candidate, parts)]
            for block in blocks:
                drop = set(block)
                trial = [i for i in candidate if i not in drop]
                result = self.assess(trial, f'reduce_{len(self.trials):04d}')
                if self.quality(result, anchors) >= quality:
                    candidate = trial
                    parts = max(2, parts-1)
                    break
            else:
                if parts == len(candidate):
                    break
                parts = min(2*parts, len(candidate))
        return sorted(candidate)


def record_crops(folder, mode, params, body, dev, size):
    rows = []
    for frame, camera in dev.items():
        dest = folder/str(frame)
        dest.mkdir(parents=True, exist_ok=True)
        if mode == 'isolated':
            result = isolated_score(dest, mode, *body_state(params, body), camera, size)
        else:
            result = score_patch(dest, mode, full_patch(params, camera, size), camera)
        rows.append({'frame': frame, **result})
    return rows


def contact_sheet(out, seeds, frames):
    modes = ('endpoint', 'isolated', 'frozen', 'all_local', 'smallest')
    width, height = 270, 73
    canvas = Image.new('RGB', (width*len(modes), 26 + height*len(seeds)*len(frames)), 'white')
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(('Original endpoint', 'Body rows alone', 'Frozen start',
                                 'All local rows restored', 'Smallest restoration tested')):
        draw.text((col*width+8, 7), label, fill='black')
    for row, (seed, frame) in enumerate((s, f) for s in seeds for f in frames):
        y = 26 + row*height
        draw.text((8, y+2), f'Seed {seed}  /  Frame {frame}', fill='black')
        for col, mode in enumerate(modes):
            with Image.open(out/f'seed{seed}'/str(frame)/f'{mode}_rgb.png') as crop:
                crop.thumbnail((width-16, height-21))
                canvas.paste(crop, (col*width+8, y+17))
    canvas.save(out/'body_compositing.png')


@torch.no_grad()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    archives = (protected.OUTPUT, REPLAY.OUTPUT, REPLAY.fitted.OUTPUT)
    for archive in archives:
        REPLAY.previous.check_record(archive)
    archived = read(protected.OUTPUT/'protected_protocol.json')
    selection = read(REPLAY.fitted.OUTPUT/'frozen_selection.json')
    REPLAY.previous.OUTPUT = REPLAY.tight.OUTPUT = out
    _, _, _, booth, _, protocol = REPLAY.previous.prepare()
    dev = REPLAY.fitted.development_views(booth, out)
    wall_cameras = archived['wall_development_views']
    wall_frames = {entry['frame'] for entry in wall_cameras}
    holdouts = set(booth.room) | {frame for setup in booth.setup.values() for frame in setup['roles']['score']}
    cap = protocol['gaussians']
    require(cap == 120064 and list(dev) == archived['text_development_views'] and
            (wall_frames | set(dev)) <= set(booth.fit) and not (wall_frames | set(dev)) & holdouts and
            protected.WALL_FRAME in holdouts, 'Changed cap or development split')
    write(out/'protocol.json', {
        'updates': 0, 'gaussians': cap, 'body_rows': protected.BODY_ROWS, 'text_development': list(dev),
        'wall_development': wall_cameras, 'held_out_wall_frame': protected.WALL_FRAME,
        'candidate_pool': 'Changed non-body rows whose projected raster bounds overlap the rectification '
                          'in either source or endpoint, inclusive of bilinear neighbours',
        'depth_groups': 'Most camera-facing of start/endpoint centre signed depth, within 2 mm is near',
        'objective': 'Preserve exact frozen reads first, then maximize exact reads across four views. '
                     'Minimize rows among tested group starts, with chunk deletion and single-deletion checks.',
        'wall_guard': protocol['room_guard'], 'runner_sha256': sha(Path(__file__)),
        'archives': {a.name: sha(a/'verification.json') for a in archives}})
    crop_rows, summary, walls, trials, receipt = [], [], [], [], {}
    for seed in protocol['seeds']:
        folder = out/f'seed{seed}'
        endpoint_path = protected.OUTPUT/f'seed{seed}/original/model.pt'
        start_path = REPLAY.OUTPUT/f'seed{seed}/start.pt'
        endpoint = torch.load(endpoint_path, map_location='cuda', weights_only=True)
        frozen = torch.load(start_path, map_location='cpu', weights_only=True)['params']
        frozen = {key: value.cuda() for key, value in frozen.items()}
        with np.load(REPLAY.tight.source_paths(seed)['allocation']) as allocation:
            body = torch.tensor(allocation['right'][:protected.BODY_ROWS], device='cuda')
        require(len(body.unique()) == len(body) == protected.BODY_ROWS and
                endpoint.keys() == frozen.keys() and
                all(len(v) == len(frozen[k]) == cap and REPLAY.tight.bit_equal(v[body], frozen[k][body])
                    for k, v in endpoint.items()), f'Changed body at seed {seed}')
        full_scores = {}

        def record(mode, params, count):
            rows = record_crops(folder, mode, params, body, dev, booth.size)
            crop_rows.extend({'seed': seed, 'restored_rows': count, **row} for row in rows)
            exact = [r['frame'] for r in rows if r['ocr_exact']]
            full_scores[mode] = set(exact)
            summary.append({'seed': seed, 'mode': mode, 'restored_rows': count, 'exact': len(exact),
                            'exact_frames': ' '.join(map(str, exact)), 'mean_cer': np.mean([r['cer'] for r in rows]),
                            'mean_stroke_contrast': np.mean([r['stroke_contrast_8bit'] for r in rows])})
            return rows

        endpoint_rows = record('endpoint', endpoint, 0)
        trace = read_csv(endpoint_path.parent/'body_trace.csv')
        require({int(r['frame']): r['render_sha256'] for r in trace if r['count'] == '1100'} ==
                {r['frame']: r['render_sha256'] for r in endpoint_rows}, 'Endpoint crops changed')
        record('isolated', endpoint, 0)
        record('frozen', frozen, 0)
        anchors = set(selection[str(seed)]['exact_frames'])
        require(full_scores['frozen'] == anchors, 'Frozen development reads changed')
        groups, depth = local_groups(endpoint, frozen, body, dev, booth.size)
        search = CropSearch(endpoint, frozen, dev, booth.size)
        specs = {'endpoint': [], **groups}
        layers = ('front', 'near', 'rear')
        specs.update({'+'.join(pair): sorted(set(groups[pair[0]]) | set(groups[pair[1]]))
                      for pair in combinations(layers, 2)})
        for layer in ('all_local', *layers):
            ordered = sorted(groups[layer], key=depth.__getitem__, reverse=True)
            specs.update({f'{layer}_first_{n}': ordered[:n] for n in (1, 2, 4, 8, 16, 32, 64, 128)
                          if n < len(ordered)})
        for label, ids in specs.items():
            search.assess(ids, label)
        quality = max(search.quality(result, anchors) for result in search.cache.values())
        require(quality[1] > 0, f'No local group recovered an exact read at seed {seed}')
        starts = sorted((ids for ids, result in search.cache.items() if search.quality(result, anchors) == quality),
                        key=lambda ids: (len(ids), ids))
        print(f'Seed {seed}: {len(groups["all_local"])} local rows, best anchor/total {quality}, '
              f'smallest initial group {len(starts[0])}', flush=True)
        reduced = [search.minimize(ids, quality, anchors, depth) for ids in starts[:2]]
        smallest = min(reduced, key=lambda ids: (len(ids), ids))
        for i in smallest:
            trial = [row for row in smallest if row != i]
            require(search.quality(search.assess(trial, f'delete_{i}'), anchors) < quality,
                    'Single-deletion check did not reach a local minimum')
        params = restore_rows(endpoint, frozen, smallest)
        other = torch.ones(cap, dtype=torch.bool, device='cuda')
        other[smallest] = False
        require(all(REPLAY.tight.bit_equal(value[other], endpoint[key][other]) and
                    REPLAY.tight.bit_equal(value[smallest], frozen[key][smallest])
                    for key, value in params.items()), 'Unselected rows changed')
        record('all_local', restore_rows(endpoint, frozen, groups['all_local']), len(groups['all_local']))
        record('smallest', params, len(smallest))
        require(len(full_scores['smallest']) == quality[1] and
                len(full_scores['smallest'] & anchors) == quality[0], 'Search and saved exact scores differ')
        for count in (1, 2):
            for fields in combinations(FIELDS, count):
                keys = [key for field in fields for key in FIELDS[field] if key in endpoint]
                record('+'.join(fields), restore_rows(endpoint, frozen, smallest, keys), len(smallest))
        write(folder/'groups.json', {'depth_and_overlap_groups': groups, 'smallest_rows': smallest,
                                    'tested_row_sets': search.trials})
        for label, ids in search.trials.items():
            for frame, raw in search.cache[ids].items():
                answer = dev[frame]['ref']['answer']
                trials.append({'seed': seed, 'trial': label, 'rows': len(ids), 'frame': frame,
                               'ocr_raw': raw, 'ocr_exact': int(raw == answer), 'cer': cer(raw, answer)})
        receipt[str(seed)] = {'endpoint_sha256': sha(endpoint_path), 'start_sha256': sha(start_path),
                              'smallest_rows': len(smallest), 'groups_sha256': sha(folder/'groups.json'),
                              'frozen_exact': sorted(anchors), 'recovered_exact': sorted(full_scores['smallest']),
                              'single_deletion_verified': True, 'unique_sets_scored': len(search.cache)}
        print(f'Seed {seed}: verified {len(smallest)} restored rows after {len(search.cache)} unique trials', flush=True)

    csv_rows(out/'body_scores.csv', crop_rows)
    csv_rows(out/'body_summary.csv', summary)
    csv_rows(out/'search_trials.csv', trials)
    write(out/'development_selection.json', {'seeds': receipt, 'trials_sha256': sha(out/'search_trials.csv')})
    contact_sheet(out, protocol['seeds'], dev)
    wall = protected.WallViews(booth, wall_cameras, out)
    wall_summary = []
    for seed in protocol['seeds']:
        folder = out/f'seed{seed}'
        endpoint = torch.load(protected.OUTPUT/f'seed{seed}/original/model.pt', map_location='cuda', weights_only=True)
        frozen = torch.load(REPLAY.OUTPUT/f'seed{seed}/start.pt', map_location='cpu', weights_only=True)['params']
        frozen = {key: value.cuda() for key, value in frozen.items()}
        chosen = read(folder/'groups.json')
        baseline = {row['frame']: row for row in wall.measure(endpoint)}
        for mode, ids in [('smallest', chosen['smallest_rows']),
                          ('all_local', chosen['depth_and_overlap_groups']['all_local'])]:
            rows = []
            for row in wall.measure(restore_rows(endpoint, frozen, ids)):
                base = baseline[row['frame']]
                rows.append({'seed': seed, 'mode': mode, 'restored_rows': len(ids), **row,
                             **{f'endpoint_{key}': base[key] for key in ('wall_psnr_db', 'off_panel_psnr_db')},
                             'wall_delta_db': row['wall_psnr_db'] - base['wall_psnr_db'],
                             'off_panel_delta_db': row['off_panel_psnr_db'] - base['off_panel_psnr_db']})
            walls.extend(rows)
            delta = {key: (np.mean([r[key] for r in rows]), min(r[key] for r in rows))
                     for key in ('wall_delta_db', 'off_panel_delta_db')}
            wall_summary.append({'seed': seed, 'mode': mode, 'restored_rows': len(ids),
                                 **{f'{op}_{key}': delta[key][i] for key in delta
                                    for i, op in enumerate(('mean', 'worst'))}})
    csv_rows(out/'wall_scores.csv', walls)
    csv_rows(out/'wall_summary.csv', wall_summary)
    write(out/'verification.json', {'status': 'verified', 'sha256': {
        path.relative_to(out).as_posix(): sha(path) for path in sorted(out.rglob('*')) if path.is_file()}})


if __name__ == '__main__':
    main()
