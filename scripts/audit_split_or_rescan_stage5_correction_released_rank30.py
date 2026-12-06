"""Run the corrected production score adapter on the released rank30 DA artifacts (CPU)."""

import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

import evaluate_split_or_rescan_stage5_endpoint_matrix as evaluator
from register_split_or_rescan_stage2 import read, sha
from run_split_or_rescan_exposure import freeze


RELEASE = Path('results/split_or_rescan/stage5_recovery_step3_residual_plane_two_rooms_20261204')
MATRIX = RELEASE / 'development/rank30/matrix'
CONTROL = RELEASE / 'development/rank30/plane_DA'
CANDIDATE = RELEASE / 'two_scale_development/rank30'
OUT = Path('results/split_or_rescan/stage5_development_first_correction_20261206')


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    protocol = read(CANDIDATE / 'protocol.json')
    words = tuple(protocol['roles'])
    score_frames = {word: list(protocol['roles'][word]['score']) for word in words}
    totals = {word: 0 for word in words}
    cer_errors = {word: 0 for word in words}
    cer_characters = {word: 0 for word in words}
    candidate_records, control_records, seed_rows = {}, {}, {}
    input_paths = [CANDIDATE / 'protocol.json', CANDIDATE / 'decision.json',
                   CANDIDATE / 'paired_reads.csv', MATRIX / 'score_release.json']

    for seed in evaluator.SEEDS:
        candidate = CANDIDATE / f'seed{seed}' / 'DA'
        control = CONTROL / f'seed{seed}' / 'DA'
        context = csv_rows(candidate / 'context.csv')
        text = csv_rows(candidate / 'text.csv')
        native_context = {row['frame']: float(row['off_target_psnr_db'])
                          for row in csv_rows(MATRIX / f'seed{seed}' / 'AA' / 'context.csv')}
        metrics = evaluator.row_from_scored_artifacts(
            words, score_frames, text, context, native_context,
            read(candidate / 'receipt.json'), read(candidate / 'measured_replay_work.json'))
        for word in words:
            totals[word] += metrics[f'{word}_exact']
            cer_errors[word] += metrics[f'{word}_cer_errors']
            cer_characters[word] += metrics[f'{word}_cer_characters']
        seed_rows[str(seed)] = {
            'exact_by_word': {word: metrics[f'{word}_exact'] for word in words},
            'exact_reads': metrics['exact_reads'],
            'cer_errors_by_word': {word: metrics[f'{word}_cer_errors'] for word in words},
            'cer_characters_by_word': {word: metrics[f'{word}_cer_characters'] for word in words},
            'cer_errors': metrics['cer_errors'], 'cer_characters': metrics['cer_characters'],
            'cer': metrics['cer'], 'external_replay_seconds': metrics['replay_seconds']}
        candidate_records[seed] = {(row['target'], row['frame']): row for row in text}
        control_records[seed] = {(row['target'], row['frame']): row for row in csv_rows(control / 'text.csv')}
        input_paths.extend([candidate / name for name in ('text.csv', 'context.csv', 'receipt.json',
                                                           'installation.json', 'model.pt', 'updates.csv',
                                                           'measured_replay_work.json')])
        input_paths.extend([control / name for name in ('text.csv', 'receipt.json', 'installation.json',
                                                        'model.pt', 'updates.csv',
                                                        'measured_replay_work.json')])
        input_paths.extend([MATRIX / f'seed{seed}' / 'AA' / 'context.csv',
                            MATRIX / f'seed{seed}' / 'AA' / 'receipt.json'])

    paired = []
    for row in csv_rows(CANDIDATE / 'paired_reads.csv'):
        seed = int(row['seed'])
        key = row['word'], row['frame']
        old, new = control_records[seed][key], candidate_records[seed][key]
        require_equal = (row['original_ocr'] == old['ocr']
                         and row['revised_ocr'] == new['ocr']
                         and int(row['original_exact']) == int(old['exact'])
                         and int(row['revised_exact']) == int(new['exact']))
        if not require_equal:
            raise ValueError(f'Paired read changed for {seed}/{key}')
        paired.append({**row,
                       'original_cer_errors': evaluator.character_edit_distance(row['word'], row['original_ocr']),
                       'revised_cer_errors': evaluator.character_edit_distance(row['word'], row['revised_ocr']),
                       'cer_characters': len(row['word'])})

    decision = read(CANDIDATE / 'decision.json')
    candidate_exact = sum(totals.values())
    paired_candidate_exact = sum(int(row['revised_exact']) for row in paired)
    control_exact = sum(int(row['original_exact']) for row in paired)
    if totals != decision['revised']['raw_by_word'] or candidate_exact != decision['revised']['raw_exact']:
        raise ValueError('Production score aggregation differs from the released revised decision')
    if paired_candidate_exact != candidate_exact:
        raise ValueError('Paired candidate exact reads differ from production aggregation')
    if control_exact != decision['original_plane']['raw_exact']:
        raise ValueError('Released paired control count differs from the released control decision')

    missing_ad = [not (CANDIDATE / f'seed{seed}' / 'AD').exists() for seed in evaluator.SEEDS]
    if not all(missing_ad):
        raise ValueError('The released rank30 two-scale archive unexpectedly contains AD outcomes')
    unavailable = evaluator.family_oracle(
        {}, {('two_scale', 'DA'): True, ('two_scale', 'AD'): False})
    if unavailable['status'] != 'undetermined' or unavailable['value'] is not None:
        raise ValueError('An unreleased AD direction must remain undetermined')

    doc = {'audit': 'corrected-production-score-adapter-rank30', 'correction_version': 2,
           'released_room': read(CANDIDATE / 'decision.json')['room'], 'direction': 'DA',
           'score_frames_by_word': score_frames,
           'revised': {'exact_by_word': totals, 'exact_reads': candidate_exact,
                       'cer_errors_by_word': cer_errors, 'cer_characters_by_word': cer_characters,
                       'cer_errors': sum(cer_errors.values()),
                       'cer_characters': sum(cer_characters.values()),
                       'cer': sum(cer_errors.values()) / sum(cer_characters.values()),
                       'per_seed': seed_rows},
           'paired': {'records': paired, 'count': len(paired),
                      'original_exact_reads': control_exact,
                      'revised_exact_reads': paired_candidate_exact,
                      'original_cer_errors': sum(row['original_cer_errors'] for row in paired),
                      'revised_cer_errors': sum(row['revised_cer_errors'] for row in paired)},
           'released_decision_match': {'candidate_exact': candidate_exact,
                                       'candidate_raw_exact': decision['revised']['raw_exact'],
                                       'control_exact': control_exact,
                                       'control_raw_exact': decision['original_plane']['raw_exact']},
           'direction_coverage': {'DA': 'verified from released score files', 'AD': 'unavailable',
                                  'two_scale_family_status': unavailable['status'],
                                  'missing': unavailable['missing'], 'value': unavailable['value']},
           'input_sha256': {path.resolve().as_posix(): sha(path) for path in sorted(set(input_paths))},
           'evaluator_sha256': sha(Path(evaluator.__file__))}
    OUT.mkdir(parents=True, exist_ok=True)
    freeze(OUT / 'released_rank30_score_aggregation.json', doc)
    print(json.dumps({'exact_by_word': totals, 'exact_reads': candidate_exact,
                      'cer_errors': sum(cer_errors.values()),
                      'cer_characters': sum(cer_characters.values()),
                      'cer': doc['revised']['cer'], 'paired_rows': len(paired),
                      'control_exact': control_exact, 'AD': unavailable['status']}, indent=1))


if __name__ == '__main__':
    main()
