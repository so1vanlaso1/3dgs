"""Sample the released UNDERWEAR training views at both held-out word widths."""

import cv2
import numpy as np
import torch

import audit_split_or_rescan_stage5_clothing_strokes as audit
from probe_split_or_rescan_stage5_child_visibility import OUT, read, replay, require


def transcribe(image, quad, dims, factor):
    size = np.rint(np.array(image.shape[::-1]) * factor).astype(int)
    ratio = size / np.array(image.shape[::-1])
    reduced = cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA)
    projected = np.float32((quad + .5) * ratio - .5)
    transform = cv2.getPerspectiveTransform(projected, audit.rect((0, 0, dims[0]-1, dims[1]-1)))
    return replay.transcript(cv2.warpPerspective(reduced, transform, dims), False)


@torch.inference_mode()
def run():
    source, matrix, _ = audit.panel.room(19, read(audit.panel.REGISTRATION))
    scene = audit.trial.shared.confirmation.ConfirmationScene(source, audit.OUT / matrix.parent.name)
    require(read(scene.out / 'protocol.json') == read(matrix / 'protocol.json'), 'Protocol mismatch')
    scene.views = {f: replay.f32(pose) for f, pose in scene.pose4.items()}
    word = 'UNDERWEAR'
    dims = tuple(scene.targets[word]['crop_size'])
    root = matrix.parent / 'plane_DA'
    archive = {(int(r['seed']), int(r['frame']), r['arm']): r['ocr'] for r in replay.read_csv(OUT / 'per_view.csv')
               if r['word'] == word and r['role'] == 'targeted'}
    rows = []
    for seed in replay.matrix.SEEDS:
        branch = root / f'seed{seed}/DA'
        seal = read(root / 'score_release.json')[str(seed)]
        install = read(replay.matrix.check_file(branch / 'installation.json', seal['installation.json']))
        params = torch.load(replay.matrix.check_file(branch / 'model.pt', seal['model.pt']),
                            weights_only=True, map_location='cuda')
        for arm in ('original', 'double_odds'):
            if arm == 'double_odds':
                params['opacities'][install['row_ids']] += np.log(2)
            for frame in scene.roles[word]['targeted']:
                (pose, camera, photo, _), size = scene.photo(word, frame)
                rendered = replay.render(params, pose, camera, size)[0].clamp(0, 1)
                quad = np.float32(scene.records[word][frame]['quad'])
                x, y, _, _ = cv2.boundingRect(quad)
                quad -= [max(0, x-18), max(0, y-18)]
                width = scene.records[word][frame]['width_px']
                samples = [(arm, rendered, archive[seed, frame, arm])]
                if seed == replay.matrix.SEEDS[0] and arm == 'original':
                    samples.append(('photo', photo, word))
                for name, rgb, expected in samples:
                    image = cv2.cvtColor(rgb[0].mul(255).round().byte().cpu().numpy(), cv2.COLOR_RGB2GRAY)
                    require(transcribe(image, quad, dims, 1.) == expected, 'Native OCR did not reproduce')
                    for reference in scene.roles[word]['score']:
                        target = scene.records[word][reference]['width_px']
                        require(0 < target < width, 'Expected a smaller score view')
                        ocr = transcribe(image, quad, dims, target/width)
                        rows.append(dict(arm=name, seed='' if name == 'photo' else seed, frame=frame,
                                         width_reference=reference, original_width=width, target_width=target,
                                         native_ocr=expected, reduced_ocr=ocr, reduced_exact=int(ocr == word)))
    require(len(rows) == 28, 'Missing sampling controls')
    replay.csv_rows(OUT / 'sampling.csv', rows)


if __name__ == '__main__':
    run()
