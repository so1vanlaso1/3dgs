"""Replay one sealed supplemental photo substitution against its released plane control."""

from argparse import ArgumentParser
from dataclasses import replace
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch

import probe_split_or_rescan_stage5_clothing_edge_placement as checks
from screen_split_or_rescan_stage5_photo_pair_archive import archive, OUT, ROOMS, screen


read, sha, freeze, require = screen.read, screen.sha, screen.freeze, screen.require
replay, joint = screen.replay, screen.joint


def link(source, destination, digest=None):
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.link(source, destination)
    require(sha(destination) == (digest or sha(source)), f'Image or fit archive mismatch: {destination}')


def replace_source(source, matrix, packet, directory):
    old = read(matrix / 'protocol.json')
    split = read(source.out / 'source_split.json')
    localized = read(source.out / 'withheld_localization.json')
    key = tuple(source.roles)[packet['case'].index('D')]
    word = packet['word']
    target = localized['targets'][key]
    removed = set(packet['originals']) - set(packet['selected_pair'])
    members = {row['frame']: row for row in packet['observations']}
    for frame in removed:
        del target['roles'][str(frame)]
        del localized['queries'][str(frame)]
    destination = directory / 'source'
    destination.mkdir(exist_ok=True)
    for frame in set(packet['selected_pair']) - set(packet['originals']):
        row = members[frame]
        pose = row['pose']
        localized['queries'][str(frame)] = {'cam_from_world': pose['pose'], 'inliers': pose['inliers']}
        target['roles'][str(frame)] = {'frame': frame, 'role': 'targeted', 'p90_px': row['p90_px'],
                                       'quad_median_error_px': pose['error'], 'ocr': row['native_ocr']}
        filename = Path('undistorted') / f'{frame:05d}.png'
        origin = directory.parent / f"rank{packet['rank']:02d}/rank{packet['rank']:02d}_screen/fit_source"
        link(origin / filename, destination / filename, row['photo_sha256'])
    split['roles'][key]['targeted'] = packet['selected_pair']
    for f, digest in old['frame_sha256'].items():
        if int(f) not in removed:
            filename = Path('undistorted') / f'{int(f):05d}.png'
            link(source.out / filename, destination / filename, digest)
    for path in (*sorted((source.out / 'fit_only/0').glob('*.bin')), source.out / 'fit_only/receipt.json'):
        link(path, destination / path.relative_to(source.out))
    freeze(destination / 'source_split.json', split)
    freeze(destination / 'withheld_localization.json', localized)
    scene = screen.trial.shared.confirmation.ConfirmationScene(replace(source, out=destination, roles=split['roles']), directory)
    for field in ('fit', 'context', 'target_geometry', 'fit_scene_scale', 'initial_center', 'seeds'):
        require(read(directory / 'protocol.json')[field] == old[field], f'Changed {field}')
    old['roles'][word]['targeted'] = packet['selected_pair']
    require(scene.roles == old['roles'], 'Changed another source role')
    return scene


def train(scene, seed, case, matrix, control, released):
    root = scene.out / f'seed{seed}'
    dst = root / case
    old = control / root.name / case
    dst.mkdir(parents=True, exist_ok=True)
    for name, digest in released[str(seed)].items():
        replay.matrix.check_file(old / name, digest)
    receipt = read(old / 'receipt.json')
    for name, hash_value in (('warm.pt', receipt['start_sha256']), ('schedule.json', receipt['schedule_sha256']),
                             ('allocation.json', sha(control / root.name / 'allocation.json'))):
        link(matrix / root.name / name, root / name, hash_value)
    original_install = replay.matrix.install_split
    grid = read(old / 'installation.json')

    @torch.no_grad()
    def install_split(params, optimizers, parents, donors):
        ids = np.concatenate((parents, donors))
        require(ids.tolist() == grid['row_ids'], 'Split row IDs changed')
        original_install(params, optimizers, parents, donors)
        rows = torch.as_tensor(ids, device='cuda')
        require(params['scales'][rows].exp().amax(1).tolist() == grid['archived_strategy_post_split_max_sigmas'],
                'Initial split scales changed')
        params['means'][rows] = replay.f32(grid['positions'])
        params['scales'][rows] = params['scales'][rows].clamp(max=np.log(grid['initial_sigma_cap']))
        require(params['scales'][rows].exp().amax(1).tolist() == grid['installed_max_sigmas'], 'Plane scales changed')
        freeze(dst / 'installation.json', grid)

    timing = dst / 'measured_replay_work.json'
    if not timing.exists():
        require(not (dst / 'receipt.json').exists(), 'Completed replay lacks direct timing')
        torch.cuda.synchronize()
        start = perf_counter()
        with patch.object(replay.matrix, 'install_split', install_split), patch.object(joint, 'RECIPE', Path(__file__)):
            joint.branch(scene, seed, case)
        torch.cuda.synchronize()
        freeze(timing, {'end_to_end_seconds': perf_counter() - start, 'receipt_sha256': sha(dst / 'receipt.json')})
    replay.matrix.check_file(dst / 'receipt.json', read(timing)['receipt_sha256'])
    new = read(dst / 'receipt.json')
    fields = ('start_sha256', 'schedule_sha256', 'split', 'gaussians', 'optimizer_steps', 'forward_renders',
              'backward_passes', 'supplemental_unique_images')
    require(all(new[f] == receipt[f] for f in fields) and new['photo_frames'] == scene.roles[new['target']]['targeted'],
            'Budget mismatch')
    for name, digest in new['sha256'].items():
        replay.matrix.check_file(dst / name, digest)
    before = replay.read_csv(old / 'updates.csv')
    after = replay.read_csv(dst / 'updates.csv')
    mapped = dict(zip(receipt['photo_frames'], new['photo_frames'], strict=True))
    for a, b in zip(before, after, strict=True):
        expected = str(mapped[int(a['frame'])]) if a['role'] == 'extra_targeted' else a['frame']
        require(b['frame'] == expected and all(a[k] == b[k] for k in ('step', 'role', 'original_frame')),
                'The update or photo-slot schedule changed')
    return dst


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--equal', action='store_true', help='Use the equally readable secondary comparison')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    seal = OUT / ('equal_pair_selection.json' if args.equal else 'pair_selection.json')
    selection = read(seal)
    require(selection['selection'] is not None, 'Source qualification yielded no alternative pair')
    name = selection['selection']['room']
    reference = selection['screens'][name]
    path = replay.matrix.check_file(Path(reference['path']), reference['sha256'])
    packet = read(path)
    source, matrix = archive.inputs()[name]
    case = packet['case']
    control = archive.plane.OUT if name == archive.FLORAL and case == 'DA' else archive.OUT / name / case
    released = read(control / 'score_release.json')
    directory = OUT / name
    directory.mkdir(exist_ok=True)
    scoring = read(archive.OUT / 'design.json')['comparator_sha256']
    comparators = [read(replay.matrix.check_file(Path(p), d)) for p, d in scoring.items()]
    baseline = comparators[0][name] if name in archive.TRANSFER[:2] else comparators[1 if name == ROOMS[2] else 2]
    fixed, native = baseline['strongest_fixed'], baseline['native']
    arm_path = archive.OUT / 'arm_scores.json'
    replay.matrix.check_file(arm_path, read(archive.OUT / 'decision.json')['arm_scores_sha256'])
    scores = read(arm_path)[name][case]
    freeze(directory / 'replay_registration.json', {
        'room': name, 'case': case, 'originals': packet['originals'], 'selected_pair': packet['selected_pair'],
        'seeds': list(archive.seeds), 'visibility': 'Original opacity recipe.', 'fresh_room_confirmation': False,
        'equally_readable_at_source': args.equal,
        'sha256': {p.as_posix(): sha(p) for p in (Path(__file__), seal, path, control / 'score_release.json', arm_path)},
    })
    scene = replace_source(source, matrix, packet, directory)
    scene.load_cuda()
    branches = {seed: train(scene, seed, case, matrix, control, released) for seed in archive.seeds}
    freeze(directory / 'pre_score_release.json', {
        str(seed): {f: sha(branch / f) for f in ('model.pt', 'receipt.json', 'installation.json', 'measured_replay_work.json')}
        for seed, branch in branches.items()})
    online = {}
    choices = read(matrix / 'choices.json')
    for row in scores:
        seed = row['seed']
        prior = read(control / f'seed{seed}/{case}/receipt.json')['replay_seconds']
        online[seed] = max(0., row['base_charged_seconds'] - prior) + max(
            choices.get('decision_seconds', {}).get('residual_targeted', 0.), 0.)
    metrics = {(seed, case): checks.score(scene, matrix, branch) for seed, branch in branches.items()}
    evaluator = screen.trial.shared.step3.evaluate_case
    result = evaluator(metrics, case, scene.words, online, packet['seconds'], native)
    replay_only = evaluator(metrics, case, scene.words, online, 0., native)
    original = sum(row['exact'] for row in scores)
    paired = []
    for row in scores:
        previous = {(r['target'], r['frame']): r for r in row['reads']}
        for new in replay.read_csv(branches[row['seed']] / 'text.csv'):
            old = previous[new['target'], new['frame']]
            paired.append({'seed': row['seed'], 'word': new['target'], 'frame': new['frame'],
                           'original_ocr': old['ocr'], 'revised_ocr': new['ocr'],
                           'original_exact': old['exact'], 'revised_exact': new['exact']})
    replay.csv_rows(directory / 'paired_reads.csv', paired)
    raw = result['raw_exact']
    freeze(directory / 'decision.json', {
        'original_plane_exact': original, 'revised': result, 'replay_guards_excluding_source_screen': replay_only,
        'equally_readable_at_source': args.equal,
        'source_screen_seconds_per_seed': packet['seconds'], 'fixed_best': fixed, 'native': native,
        'paired_lead': raw-original, 'fixed_lead': raw-fixed, 'can_claim_extra_read': raw > original,
        'development_probe_pass': raw > original and raw > fixed and raw >= native and result['all_selected_guards'],
        'formal_stage5_complete': False, 'stage6_ready': False,
    })
    print(name, f'revised {raw}/12, original {original}/12, best fixed {fixed}/12', flush=True)


if __name__ == '__main__':
    main()
