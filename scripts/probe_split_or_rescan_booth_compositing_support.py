"""Diagnose compositing drift with paired local restorations and a room transplant."""

from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
import torch

import run_split_or_rescan_booth_compositing_replay as matched
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_booth_joint import require


replay = matched.replay
local = matched.local
protected = matched.protected
OUTPUT = matched.OUTPUT.with_name('stage4_booth_right_compositing_support_20261201')


def endpoint(seed, arm):
    folder = matched.OUTPUT/f'seed{seed}'/arm
    receipt = folder/'receipt.json'
    deadline = monotonic() + 400
    while not receipt.exists() and monotonic() < deadline:
        sleep(2)
    record = read(receipt)
    require(sha(folder/'model.pt') == record['artifacts']['model.pt'] and record['seed'] == seed and
            record['arm'] == arm and record['protocol_sha256'] == sha(matched.OUTPUT/'protected_protocol.json'),
            'Changed source endpoint')
    return torch.load(folder/'model.pt', map_location='cuda', weights_only=True), record['artifacts']['model.pt']


@torch.no_grad()
def main():
    cv2.setNumThreads(2)
    OUTPUT.mkdir(exist_ok=True)
    replay.previous.OUTPUT = replay.tight.OUTPUT = OUTPUT
    _, _, _, booth, _, protocol = replay.previous.prepare()
    dev = replay.fitted.development_views(booth, OUTPUT)
    recipe_path = matched.OUTPUT/'protected_protocol.json'
    wall = protected.WallViews(booth, read(recipe_path)['wall_development_views'], OUTPUT)
    selection = local.OUTPUT/'geometry_opacity'/'selection.json'
    require(sha(selection) == read(recipe_path)['selection_sha256'], 'Changed local scope')
    selected = read(selection)['seeds']
    freeze(OUTPUT/'probe.json', {
        'runner_sha256': sha(Path(__file__)), 'source_protocol_sha256': sha(recipe_path),
        'text_views': list(dev), 'uses_heldout_metrics': False, 'updates': 0,
        'group_membership': 'Union of original and photo development-footprint contributors at start or endpoint',
        'cases': ['endpoint', 'selected_colors', 'front_and_near_geometry_alpha', 'all_geometry_alpha', 'all_local',
                  'all_local_with_original_body_geometry', 'room_oracle_original_exterior_photo_reservation'],
        'room_oracle_is_diagnostic_only': True,
    })
    text, room, summary, hashes, support = [], [], [], {}, {}
    for seed in protocol['seeds']:
        with np.load(replay.tight.source_paths(seed)['allocation']) as allocation:
            right = torch.from_numpy(allocation['right'].copy()).cuda()
        body = right[:protected.BODY_ROWS]
        source = replay.OUTPUT/f'seed{seed}'/'start.pt'
        choice = selected[str(seed)]
        require(sha(source) == choice['start_sha256'], 'Changed start model')
        start = torch.load(source, map_location='cuda', weights_only=True)['params']
        models, groups = {}, {}
        for arm in replay.ARMS:
            models[arm], hashes[f'{seed}/{arm}'] = endpoint(seed, arm)
            groups[arm], _ = local.local_groups(models[arm], start, body, dev, booth.size)
        all_ids = sorted(set().union(*(item['all_local'] for item in groups.values())))
        close_ids = sorted(set().union(*(item[k] for item in groups.values() for k in ('front', 'near'))))
        var = [('selected_colors', choice['rows'], local.FIELDS['color']),
               ('front_and_near_geometry_alpha', close_ids, matched.FIELDS),
               ('all_geometry_alpha', all_ids, matched.FIELDS), ('all_local', all_ids, None)]
        support[str(seed)] = {'selected': choice['rows'], 'front_and_near': close_ids, 'all_local': all_ids}
        for arm in replay.ARMS:
            model = models[arm]
            cases = {'endpoint': model}
            cases.update({name: local.restore_rows(model, start, indices, fields) for name, indices, fields in var})
            cases['all_local_with_original_body_geometry'] = local.restore_rows(
                cases['all_local'], start, body.tolist(), local.FIELDS['geometry'])
            if arm == 'photos':
                cases['room_oracle_original_exterior_photo_reservation'] = local.restore_rows(
                    models['original'], model, right.tolist())
            for name, candidate in cases.items():
                folder = OUTPUT/f'seed{seed}'/arm/name
                folder.mkdir(parents=True, exist_ok=True)
                scores = protected.text_measure(candidate, dev, booth.size, folder)
                walls = list(wall.measure(candidate))
                text.extend({'seed': seed, 'arm': arm, 'case': name, **r} for r in scores)
                room.extend({'seed': seed, 'arm': arm, 'case': name, **r} for r in walls)
                exact = sum(r['ocr_exact'] for r in scores)
                summary.append({'seed': seed, 'arm': arm, 'case': name, 'exact': exact,
                                'cer': float(np.mean([r['cer'] for r in scores])),
                                'contrast': float(np.mean([r['stroke_contrast_8bit'] for r in scores])),
                                'wall_psnr_db': float(np.mean([r['wall_psnr_db'] for r in walls])),
                                'off_panel_psnr_db': float(np.mean([r['off_panel_psnr_db'] for r in walls]))})
                print(f'{seed} {arm} {name}: exact {exact}/{len(dev)}', flush=True)
    freeze(OUTPUT/'input_endpoints.json', hashes)
    freeze(OUTPUT/'support.json', support)
    for name, rows in (('body_scores', text), ('wall_scores', room), ('summary', summary)):
        csv_rows(OUTPUT/f'{name}.csv', rows)
    write(OUTPUT/'verification.json', {'status': 'verified', 'sha256': {
        p.relative_to(OUTPUT).as_posix(): sha(p) for p in sorted(OUTPUT.rglob('*'))
        if p.is_file() and p.name != 'verification.json'}})


if __name__ == '__main__':
    main()
