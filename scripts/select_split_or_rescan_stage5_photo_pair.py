"""Select a development-only photo pair using source OCR and fit-only poses."""

from itertools import combinations
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np

from audit_split_or_rescan_stage5_underwear_sampling import transcribe
from register_split_or_rescan_stage2 import project
from run_split_or_rescan_stage5_residual_plane_panel import ROOT, REGISTRATION, room, trial
from screen_split_or_rescan_stage5_panel import Archive


OUT = ROOT / 'photo_pair_development'
RETRY = ROOT / 'localization_retry.py'
RANKS = (41, 30)
QUANTILES = (.50, .75, .90)
read, sha, freeze, require = trial.read, trial.sha, trial.freeze, trial.require
replay, joint = trial.replay, trial.joint


def inputs(rank):
    source, matrix, confirmation = room(rank, read(REGISTRATION))
    require(not confirmation, 'Expected a released development room')
    case = read(matrix / 'residual_plane_choices.json')['cases']['candidate']
    key = tuple(source.roles)[case.index('D')]
    return source, matrix, case, key


def localize(source, rank, directory, key, frames):
    if not frames:
        return {}
    base = directory / f'rank{rank:02d}_screen'
    fit = base / 'fit_source'
    fit_input = ROOT / f'rank{rank:02d}_screen/fit_source/fit_only'
    joint.copy_verified(RETRY, directory / RETRY.name)
    for path in (source.spec, source.tracks):
        joint.copy_verified(path, base / path.name)
    joint.copy_verified(source.out / 'withheld_localization.json', fit / 'withheld_localization.json')
    (fit / 'undistorted').mkdir(exist_ok=True)
    for path in (fit_input / 'features.db', next(fit_input.glob('query_features_*.db')),
                 *sorted((source.out / 'fit_only/0').glob('*.bin'))):
        target = fit / 'fit_only' / ('0' if path.suffix == '.bin' else '') / path.name
        joint.copy_verified(path, target)
    result = base / 'alternate_localization_retry.json'
    if not result.exists():
        subprocess.run([sys.executable, str(directory / RETRY.name), str(rank), '--fixture', key,
                        '--extra', *map(str, frames)], check=True)
    return read(result)


def screen(rank):
    source, matrix, case, key = inputs(rank)
    directory = OUT / f'rank{rank:02d}'
    directory.mkdir(exist_ok=True)
    cached = directory / 'source_screen.json'
    if cached.exists():
        return read(cached)
    started = perf_counter()
    protocol = read(matrix / 'protocol.json')
    for name, digest in protocol['source_sha256'].items():
        replay.matrix.check_file(Path(name), digest)
    archive = Archive(protocol['scene'])
    localized = read(source.out / 'withheld_localization.json')
    target = localized['targets'][key]
    word, dims = target['answer'], tuple(target['crop_size'])
    held = [f for groups in source.roles.values() for frames in groups.values() for f in frames]
    originals = source.roles[key]['targeted']
    allowed = set(originals) | (source.close - set(held) - set(protocol['fit']) - set(protocol['context']))
    tracks = {int(f): row for f, row in read(source.tracks)[key].items()}
    fit = sorted(set(tracks) & set(protocol['fit']))
    widths = np.quantile([tracks[f]['width_px'] for f in fit], QUANTILES).tolist()
    minimum = 1.1 * max(target['max_fit_width_px'], *(tracks[f]['width_px'] for f in source.roles[key]['wide']))
    rows = {}
    for frame in sorted(allowed & tracks.keys()):
        track = tracks[frame]
        if track['width_px'] <= minimum or track['p90_px'] > 1.25:
            continue
        path = source.out / 'undistorted' / f'{frame:05d}.png'
        image = cv2.imread(str(path), 0) if frame in originals else cv2.cvtColor(archive.rgb(frame), cv2.COLOR_RGB2GRAY)
        quad = np.asarray(track['quad'])
        native = transcribe(image, quad, dims, 1.)
        reduced = [transcribe(image, quad, dims, width / track['width_px']) for width in widths]
        rows[frame] = {'frame': frame, 'width_px': track['width_px'], 'p90_px': track['p90_px'],
                       'native_ocr': native, 'reduced_ocr': reduced, 'robust': native == word and reduced == [word]*len(widths)}
    require(all(f in rows and rows[f]['native_ocr'] == word for f in originals), 'Original source read did not reproduce')
    robust = [f for f, row in rows.items() if row['robust'] and f not in originals]
    attempts = localize(source, rank, directory, key, robust) if not all(rows[f]['robust'] for f in originals) else {}
    poses = {int(f): p['cam_from_world'] for f, p in localized['queries'].items()}
    k = np.asarray(localized['intrinsics'])
    k[:2, 2] -= .5
    xyz = np.asarray(target['fit_quad_world'])
    fit_model = trial.shared.confirmation.pycolmap.Reconstruction(source.out / 'fit_only/0')
    poses.update({int(Path(im.name).stem): im.cam_from_world().matrix() for im in fit_model.images.values() if im.has_pose})
    paths = {f: source.out / 'undistorted' / f'{f:05d}.png' for f in poses}
    base = directory / f'rank{rank:02d}_screen/fit_source/undistorted'
    for frame in robust:
        candidates = []
        for estimate in attempts.get(str(frame), []):
            projected, depth = project(xyz, np.asarray(estimate['pose']), k)
            error = float(np.median(np.linalg.norm(projected - np.asarray(tracks[frame]['quad']), axis=1)))
            if np.all(depth > 0) and error <= 3 and estimate['inliers'] >= 30:
                candidates.append({**estimate, 'error': error})
        if candidates:
            pose = max(candidates, key=lambda x: (x['inliers'], -x['error']))
            paths[frame] = base / f'{frame:05d}.png'
            poses[frame] = pose['pose']
            rows[frame]['pose'] = pose
            rows[frame]['photo_sha256'] = sha(paths[frame])

    focus = xyz.mean(0)
    centers = {f: -p[:, :3].T @ p[:, 3] - focus for f, raw in poses.items() for p in (np.asarray(raw),)}
    pixel_hashes = {}

    def geometry(a, b):
        u, v = centers[a], centers[b]
        radius = np.linalg.norm(u) * np.linalg.norm(v)
        angle = float(np.degrees(np.arccos(np.clip((u @ v) / radius, -1, 1))))
        baseline = float(np.linalg.norm(u-v) / min(np.linalg.norm(u), np.linalg.norm(v)))
        return angle, baseline

    def duplicate(a, b):
        angle, baseline = geometry(a, b)
        if angle > 2 or baseline > .04:
            return False
        for f in (a, b):
            if f not in pixel_hashes:
                pixel_hashes[f] = replay.pixel_hash(paths[f])
        return np.count_nonzero(pixel_hashes[a] != pixel_hashes[b]) <= 4

    retained = set(held) - set(originals)
    for frame, row in rows.items():
        if row['robust'] and frame in poses:
            row['duplicates'] = [f for f in sorted(retained | set(fit)) if duplicate(frame, f)]
    eligible = [f for f, row in rows.items() if row.get('duplicates') == []]
    pairs = [(a, b) for a, b in combinations(eligible, 2) if not duplicate(a, b)]
    original_robust = all(rows[f]['robust'] for f in originals)
    pair = (max(pairs, key=lambda ab: (*geometry(*ab), -ab[0], -ab[1]))
            if pairs and not original_robust else None)
    packet = {'rank': rank, 'word': word, 'case': case, 'originals': originals, 'fit_frames': fit,
              'fit_widths_px': widths, 'min_target_width_px': minimum, 'observations': list(rows.values()),
              'original_pair_robust': original_robust, 'eligible_pairs': pairs, 'selected_pair': pair,
              'seconds': perf_counter() - started}
    freeze(cached, packet)
    print(rank, word, 'fit widths', widths, 'original reads', [rows[f]['reduced_ocr'] for f in originals],
          'robust alternates', robust, 'localized pairs', pairs, 'selected', pair, flush=True)
    return read(cached)


def main():
    cv2.setNumThreads(2)
    OUT.mkdir(exist_ok=True)
    freeze(OUT / 'registration.json', {
        'development_only': True, 'rank_order': RANKS, 'fit_width_quantiles': QUANTILES,
        'qualification': 'Keep the released fixture, fit map, score cameras, wide cameras and context views. '
                         'Screen the reserved close-pass frames for the original geometry and exact source OCR gates. '
                         'Require each selected photo to read exactly at all three fit-derived widths. '
                         'Use the first released room whose original pair fails this rule and has a qualified alternative. '
                         'Allow retaining one original photo. Rank by camera ray separation, relative baseline, then frame ID.',
        'comparison': 'One alternate pair against the same original plane replay and archived fixed-rule and Native scores. '
                      'Use the same warm starts, placement, update schedule, photo budget and seeds. '
                      'Report paired room and fixture reads with all registered guards. No new freeze.',
        'sha256': {p.as_posix(): sha(p) for p in (Path(__file__), RETRY, REGISTRATION)},
    })
    packets = []
    for rank in RANKS:
        packet = screen(rank)
        packets.append(packet)
        if packet['selected_pair']:
            break
    freeze(OUT / 'pair_selection.json', {
        'rank': packet['rank'] if packet['selected_pair'] else None, 'pair': packet['selected_pair'],
        'registration_sha256': sha(OUT / 'registration.json'),
        'source_screen_sha256': {str(p['rank']): sha(OUT / f"rank{p['rank']:02d}/source_screen.json") for p in packets},
    })


if __name__ == '__main__':
    main()
