"""Emit the frozen 15-endpoint manifest for the Split-or-Rescan crossover pilot.

Five ordinary arms (Native, Split A, RGB A, Split B, RGB B) x three seeds
(43, 71, 101). Recipes, guards and scoring settings are the archived
ordinary-action defaults frozen by the handoff and stage5-amendment-01; the
room-dependent fields (fixture order, role frames, hashes, warm-state ids)
come from the qualified room's role manifest and qualification record.

Case codes follow the registered two-fixture convention: position 1 is the
left fixture of the common reference frame, position 2 the right one;
A = Native, B = redirect splits, C = targeted RGB photographs, D = Combined,
E = extra-wide. The pilot uses A, B and C only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ARMS = ('native', 'split_a', 'rgb_a', 'split_b', 'rgb_b')
SEEDS = (43, 71, 101)
RECIPE = {
    'warm_updates': 1601,
    'core_updates': 1000,
    'extra_updates': 100,
    'schedule': 'sealed deterministic camera order per seed; photo arms reserve one '
                'supplemental photo slot every 10th update, alternating the two registered '
                'targeted photographs (50 uses each over the 100 extra updates)',
    'split_dose': {'redirected_parents': 16, 'matched_donors': 16,
                   'strategy': 'long_axis split, split_distance 0.45, opacity_reduction 0.6',
                   'applies_to': ['split_a', 'split_b'],
                   'per_target_word': True},
    'targeted_photos_per_fixture': 2,
    'gaussian_cap': 120064,
    'loss': {'original_views': 'weight 1.0: 0.8 RGB L1 + 0.2 DSSIM',
             'targeted_photos': 'weight 1.0: 0.8 masked L1 + 0.2 masked SSIM on inner support'},
    'optimizer': {'type': 'Adam, fused', 'eps': 1e-15,
                  'means_lr': '1.6e-4 * 0.01^(step/15999)', 'schedule_end': 16000},
    'warm_state': {'path_template': 'matrix/seed{seed}/warm.pt',
                   'replay_rng_seed_offset': 500,
                   'derivation': 'archived warm-up: 1,601 updates on the room fit '
                                 'views from the registered initial state'},
    'extra_update_image_source': {
        'native': 'original-view schedule (registered core originals)',
        'split_a': 'original-view schedule (registered core originals)',
        'split_b': 'original-view schedule (registered core originals)',
        'rgb_a': 'the two registered targeted photographs of target A',
        'rgb_b': 'the two registered targeted photographs of target B',
    },
    'rendering_and_scoring': 'archived ordinary-action rendering and scoring settings',
}
GUARDS = {
    'room_preservation': {
        'comparator': 'same-seed Native on the common context views',
        'context_views': 25,
        'mean_psnr_floor_db': -0.10,
        'worst_view_psnr_floor_db': -0.50,
    },
    'split_dose': {'required_realized': 16, 'applies_to': ['split_a', 'split_b']},
    'charged_time': {
        'limit_seconds': 180.0,
        'charges': ['intervention-specific preparation', 'replay', 'online selection work',
                    'decision seconds'],
        'not_charged': ['capture seconds (recorded separately)'],
    },
}
SCORING = {
    'crop': {'width': 225, 'height': 72, 'bright': False,
             'geometry': 'centered crop through the frozen per-view crop homography at '
                         'native resolution'},
    'ocr': {'engine': 'Tesseract v5.5.3.20260724 (backend and version re-hashed at seal '
                      'time)',
            'args': '--psm 7 -l eng',
            'preprocessing': 'grayscale, Otsu threshold, 3x bicubic enlargement, 16 px '
                             'white border, strip outer whitespace',
            'normalization': 'Unicode NFKD then upper case',
            'exact_read': 'normalized OCR string equals the frozen transcript',
            'edit_metric': 'Levenshtein character edits over the reference-character '
                           'denominator (CER may exceed 1 on insertions)',
            'transcript_source': 'cross-view consensus of exact native-crop reads at '
                                 'qualification, frozen before any endpoint runs'},
    'unit': 'binary exact reading per physical view and seed; nine paired '
            'observations per target (3 views x 3 seeds)',
    'common_score_set': 'one common set of score frames and crops for all arms',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def case_codes(fixture_order_a_is_first):
    """Map arms to two-fixture case codes for the sealed fixture order."""
    if fixture_order_a_is_first:
        return {'native': 'AA', 'split_a': 'BA', 'rgb_a': 'CA',
                'split_b': 'AB', 'rgb_b': 'AC'}
    return {'native': 'AA', 'split_a': 'AB', 'rgb_a': 'AC',
            'split_b': 'BA', 'rgb_b': 'CA'}


def build(room_manifest, qualification, output):
    room = room_manifest['room']
    targets = room_manifest['targets']
    a_first = targets['A']['fixture_order_position'] == 1
    codes = case_codes(a_first)
    endpoints = []
    for arm in ARMS:
        for seed in SEEDS:
            endpoints.append({
                'endpoint': f'{arm}_s{seed}',
                'arm': arm,
                'case': codes[arm],
                'seed': seed,
                'recipe': RECIPE,
                'warm_state': {
                    **RECIPE['warm_state'],
                    'id': room['warm_states'][str(seed)]['id'],
                    'sha256': room['warm_states'][str(seed)]['sha256'],
                    'training_manifest_leak_check': (
                        'seal-time gate: warm training views exclude every score frame '
                        'and its neighboring burst (pose_separation_rule adjacency)'),
                },
                'split_allocation': ({
                    'redirected_parents': 16, 'matched_donors': 16,
                    'target_word': targets[arm.split('_')[1] if arm != 'native'
                                         else 'A']['word'] if arm in
                    ('split_a', 'rgb_a') else targets['B']['word'],
                } if arm in ('split_a', 'split_b') else
                    {'redirected_parents': 0, 'matched_donors': 0}),
                'photo_frames': (room['targets'][targets[arm.split('_')[1]]['word']]
                                 ['targeted_frames'] if arm in ('rgb_a', 'rgb_b') else []),
                'guards': GUARDS,
                'scoring': SCORING,
                'masks': room['masks'],
                'input_hashes': room['input_hashes'],
                'output_dir': f'{room["id"]}/matrix/seed{seed}/{codes[arm]}',
            })
    manifest = {
        'protocol': 'docs/SPLIT_OR_RESCAN_CROSSOVER_PILOT_HANDOFF.md',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'room': room['id'],
        'scene': room['scene'],
        'fixture_order': room['fixture_order'],
        'targets': {t: {'word': targets[t]['word'],
                        'fixture_order_position': targets[t]['fixture_order_position'],
                        'targeted_frames': targets[t]['targeted_frames'],
                        'score_frames': targets[t]['score_frames'],
                        'transcript': targets[t]['transcript']} for t in ('A', 'B')},
        'case_codes': codes,
        'endpoint_count': len(endpoints),
        'endpoints': endpoints,
        'guards': GUARDS,
        'scoring': SCORING,
        'runner_and_evaluator_versions': qualification['runner_and_evaluator_versions'],
        'proposed_commands': qualification['proposed_commands'],
        'stop_conditions': qualification['stop_conditions'],
        'seal_time_gates': [
            'warm-state training manifest excludes score frames and neighboring bursts',
            'split parent/donor inventory equals 16 redirected parents and 16 matched '
            'donors per target word per seed on all three warm states',
            'A designation confirmed by a warm-render deficit on authorized development '
            'views; B designation confirmed by targeted-photo gain evidence',
            'Tesseract backend and version hashed at seal time',
        ],
        'authorization': 'CPU qualification and registration only; no training, GPU '
                         'preflight, endpoint scoring or confirmation intake in this '
                         'phase (handoff scope boundary).',
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(output, sha(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--room-manifest', type=Path, required=True)
    parser.add_argument('--qualification', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(json.loads(args.room_manifest.read_text(encoding='utf-8')),
          json.loads(args.qualification.read_text(encoding='utf-8')),
          args.output)


if __name__ == '__main__':
    main()
