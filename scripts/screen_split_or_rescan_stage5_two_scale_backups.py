"""Recheck tracked source labels in the two unused residual-plane backups."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from register_split_or_rescan_stage2 import read, sha
from run_split_or_rescan_exposure import freeze
from score_split_or_rescan_stage2 import centered_crop
from screen_split_or_rescan_stage5_panel import Archive, rect, transcript


ROOT = Path('results/split_or_rescan/stage5_recovery_step3_residual_plane_two_rooms_20261204')
OUT = ROOT / 'two_scale_backup_intake'


def screen(rank):
    base = ROOT / f'rank{rank:02d}_screen'
    spec_path, tracks_path = (base / f'survey_{name}.json' for name in ('spec', 'tracks'))
    spec, tracks = read(spec_path), read(tracks_path)
    archive = Archive(spec['scene'])
    hashes = {p.as_posix(): sha(p) for p in (spec_path, tracks_path)}
    # One source-defined crop per label. Use the best archived count for each
    # museum label. Never pool hits obtained with different crop definitions.
    refined = {'joanna': 'joanna_crop_1.json', 'johnston': 'JOHNSTON/refinement.json'}
    findings = {}
    for key, cfg in spec['targets'].items():
        rows = tracks[key]
        if key in refined:
            path = base / refined[key]
            variant = read(path)
            assert variant['key'] == key and variant['config']['answer'] == cfg['answer']
            rows, cfg = variant['tracks'], variant['config']
            hashes[path.as_posix()] = sha(path)
        size = tuple(cfg['crop_size'])
        dest = rect((0, 0, size[0] - 1, size[1] - 1))

        def check(row):
            frame = row['frame']
            gray = cv2.cvtColor(archive.rgb(frame), cv2.COLOR_RGB2GRAY)
            crop = centered_crop(gray, cv2.getPerspectiveTransform(np.float32(row['quad']), dest), size)
            return {'frame': frame, 'ocr': transcript(crop, cfg['bright']),
                    'image_sha256': sha(archive.source_image(frame))}

        with ThreadPoolExecutor(max_workers=4) as pool:
            observations = list(pool.map(check, sorted(rows.values(), key=lambda row: row['frame'])))
        answer = cfg['answer']
        findings[key] = {'registered_answer': answer, 'observations': observations,
                         'exact_frames': [r['frame'] for r in observations if r['ocr'] == answer]}
        print(rank, answer, len(observations), findings[key]['exact_frames'], flush=True)
    freeze(OUT / f'rank{rank:02d}.json', {
        'scene': spec['scene'], 'source_files_sha256': hashes, 'source_labels': findings,
        'two_labels_with_four_source_reads': sum(len(v['exact_frames']) >= 4 for v in findings.values()) >= 2,
        'scope': 'Source OCR prerequisite only. Counts precede testing for duplicates and assigning roles.',
    })


if __name__ == '__main__':
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    for rank in (4, 15):
        screen(rank)
