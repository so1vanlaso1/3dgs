"""Paired visibility ablation on released plane checkpoints, without optimization."""

from pathlib import Path

import cv2
import numpy as np
import torch

import audit_split_or_rescan_stage5_clothing_strokes as audit


OUT = audit.ROOT / 'stroke_contributors/visibility'
read, require, replay = audit.read, audit.require, audit.replay
ARMS = ('original', 'hidden', 'double_odds')


def read_word(scene, params, word, frame, role):
    quad = np.float32(scene.records[word][frame]['quad'])
    pose, camera, size = scene.views[frame], scene.camera, scene.size
    if role == 'targeted':
        (pose, camera, _, _), size = scene.photo(word, frame)
        x, y, _, _ = cv2.boundingRect(quad)
        quad -= [max(0, x-18), max(0, y-18)]
    width, height = scene.targets[word]['crop_size']
    transform = cv2.getPerspectiveTransform(quad, audit.rect((0, 0, width-1, height-1)))
    rgb = replay.render(params, pose, camera, size)[0][0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
    crop = cv2.warpPerspective(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), transform, (width, height))
    return replay.transcript(crop, False)


@torch.inference_mode()
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    audit.panel.freeze(OUT / 'design.json', {
        'development_only': True, 'rooms': [19, 30], 'seeds': list(replay.matrix.SEEDS),
        'runner_sha256': audit.sha(Path(__file__)),
        'arms': list(ARMS), 'control': 'Original plane DA checkpoints in both rooms.',
        'contrast': 'Change only the 32 installed child opacity logits. Hide them or add log(2).',
        'outcomes': 'Treated-word exact OCR on both training poses and room exact on all four score poses.',
        'interpretation': 'A mechanism check. Record all results. Archive baseline OCR must match on every view.',
    })
    training = replay.read_csv(audit.OUT / 'comparisons.csv')
    rows = []
    for rank in (19, 30):
        source, matrix, _ = audit.panel.room(rank, read(audit.panel.REGISTRATION))
        scene = audit.trial.shared.confirmation.ConfirmationScene(source, audit.OUT / matrix.parent.name)
        require(read(scene.out / 'protocol.json') == read(matrix / 'protocol.json'), 'Protocol mismatch')
        scene.views = {f: replay.f32(pose) for f, pose in scene.pose4.items()}
        scene.camera = replay.f32(scene.k)
        root = matrix.parent / 'plane_DA'
        for seed in replay.matrix.SEEDS:
            branch = root / f'seed{seed}/DA'
            seal = read(root / 'score_release.json')[str(seed)]
            install = read(replay.matrix.check_file(branch / 'installation.json', seal['installation.json']))
            ids = torch.as_tensor(install['row_ids'], device='cuda')
            require(len(ids.unique()) == 32, 'Wrong child count')
            model = replay.matrix.check_file(branch / 'model.pt', seal['model.pt'])
            params = torch.load(model, weights_only=True, map_location='cuda')
            original = params['opacities'][ids].clone()
            expected = {(r['target'], int(r['frame']), 'score'): r['ocr'] for r in replay.read_csv(branch / 'text.csv')}
            for r in training:
                if (r['arm'] == 'Plane Combined' and r['role'] == 'targeted' and r['model_sha256'] == seal['model.pt']):
                    expected[r['word'], int(r['frame']), 'targeted'] = r['render_ocr']
            planned = {(w, f, 'score') for w in scene.words for f in scene.roles[w]['score']}
            planned.update((scene.words[0], f, 'targeted') for f in scene.roles[scene.words[0]]['targeted'])
            require(expected.keys() == planned, 'Unexpected archive view list')
            for arm in ARMS:
                if arm == 'hidden':
                    params['opacities'][ids] = -torch.inf
                elif arm == 'double_odds':
                    params['opacities'][ids] = original + np.log(2)
                for (word, frame, role), archived in expected.items():
                    prediction = read_word(scene, params, word, frame, role)
                    if arm == 'original':
                        require(prediction == archived, f'Archive OCR mismatch: {seed}/{frame}')
                    rows.append(dict(room=scene.name, seed=seed, frame=frame, word=word, role=role, arm=arm,
                                     ocr=prediction, exact=int(prediction == word), cer=replay.cer(prediction, word),
                                     model_sha256=seal['model.pt']))
    require(len(rows) == 108, 'Incomplete visibility comparison')
    replay.csv_rows(OUT / 'per_view.csv', rows)


if __name__ == '__main__':
    run()
