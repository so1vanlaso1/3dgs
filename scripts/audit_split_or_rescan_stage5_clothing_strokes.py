"""Re-render the released clothing and bedding endpoints at their label cameras."""

from argparse import ArgumentParser

import cv2
import numpy as np
import torch

import run_split_or_rescan_stage5_residual_plane_panel as panel
from screen_split_or_rescan_stage5_panel import rect


trial = panel.trial
replay = trial.replay
ROOT = panel.ROOT
OUT = ROOT / 'stroke_diagnostic'
ARMS = ('Native', 'Combined', 'Plane Combined')
read, sha, require = trial.read, trial.sha, trial.require


def save(path, image):
    require(cv2.imwrite(str(path), image), f'Could not save {path}')


def compare(source, render):
    # Source-edge masks are set independently for each photograph.
    def gradient(image):
        dx = cv2.Sobel(image, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(image, cv2.CV_32F, 0, 1)
        return np.stack((dx, dy), axis=-1)

    target, prediction = (gradient(im)[3:-3, 3:-3] for im in (source, render))
    strength = np.linalg.norm(target, axis=-1)
    selected = strength >= np.quantile(strength, .85)
    target, prediction = target[selected], prediction[selected]
    return float(np.sum(target * prediction) / np.sum(target * target))


def sheet(scene, word, frames, patches):
    rows = []
    patch_height = max(crop.shape[0] for crop, _ in patches.values())
    for role, frame in frames:
        for name in ('Photo', '43', '71', '101'):
            row = np.full((patch_height + 49, 1000), 245, dtype=np.uint8)
            cv2.putText(row, f'{frame} {role} / {name}', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, 0, 1)
            for index, arm in enumerate(ARMS):
                key = ('Photo', frame) if name == 'Photo' else (arm, int(name), frame)
                crop, ocr = patches[key]
                h, w = crop.shape
                x = 158 + 280 * index
                row[24:24 + h, x:x + w] = crop
                cv2.putText(row, f'{arm if name != "Photo" else "Photo"} | {ocr or "[empty]"}',
                            (x, patch_height + 42), cv2.FONT_HERSHEY_SIMPLEX, .43, 0, 1)
            rows.append(row)
    save(OUT / f'{scene.name}_{word}.png', np.vstack(rows))


@torch.inference_mode()
def audit(rank, registration):
    source, matrix, _ = panel.room(rank, registration)
    dest = matrix.parent
    scene_out = OUT / dest.name
    scene_out.mkdir(parents=True, exist_ok=True)
    scene = trial.shared.confirmation.ConfirmationScene(source, scene_out)
    protocol = matrix / 'protocol.json'
    require(read(scene_out / 'protocol.json') == read(protocol), 'Changed source protocol')
    scene.views = {f: replay.f32(pose) for f, pose in scene.pose4.items()}
    scene.camera = replay.f32(scene.k)
    word = scene.words[0]
    frames = [(role, f) for role in ('targeted', 'score') for f in scene.roles[word][role]]
    release = read(matrix / 'score_release.json')
    require(release['protocol_sha256'] == sha(protocol), 'Changed standard protocol seal')
    plane_release = read(dest / 'plane_DA/score_release.json')
    records, patches = [], {}
    for role, frame in frames:
        quad = np.float32(scene.records[word][frame]['quad'])
        width = float(np.linalg.norm(quad[[1, 2]] - quad[[0, 3]], axis=1).mean())
        height = float(np.linalg.norm(quad[[3, 2]] - quad[[0, 1]], axis=1).mean())
        matched_size = (240, round(240 * height / width))
        pose, camera = scene.views[frame], scene.camera
        size = scene.size
        photo = cv2.cvtColor(scene.rgb(frame), cv2.COLOR_RGB2GRAY)
        if role == 'targeted':
            (pose, camera, rgb, _), size = scene.photo(word, frame)
            x, y, _, _ = cv2.boundingRect(quad)
            quad -= [max(0, x - 18), max(0, y - 18)]
            photo = cv2.cvtColor(rgb[0].mul(255).round().byte().cpu().numpy(), cv2.COLOR_RGB2GRAY)
        crop_size = tuple(scene.targets[word]['crop_size'])
        transform = cv2.getPerspectiveTransform(quad, rect((0, 0, crop_size[0] - 1, crop_size[1] - 1)))
        matched = cv2.getPerspectiveTransform(quad, rect((0, 0, matched_size[0] - 1, matched_size[1] - 1)))
        source_crop = cv2.warpPerspective(photo, transform, crop_size)
        source_ocr = replay.transcript(source_crop, False)
        source_matched = cv2.warpPerspective(photo, matched, matched_size)
        patches['Photo', frame] = (source_matched, source_ocr)
        save(scene_out / f'{frame}_source.png', source_crop)

        for seed in replay.matrix.SEEDS:
            for arm, case in zip(ARMS, ('AA', 'DA', 'DA'), strict=True):
                is_plane = arm == 'Plane Combined'
                root = dest / 'plane_DA' if is_plane else matrix
                branch = root / f'seed{seed}' / case
                digest = plane_release[str(seed)]['model.pt'] if is_plane else release['model_sha256'][f'{seed}/{case}']
                checkpoint = replay.matrix.check_file(branch / 'model.pt', digest)
                receipt = read(branch / 'receipt.json')
                require(receipt['sha256']['model.pt'] == digest, f'Changed receipt {branch}')
                require(receipt['photo_frames'] == ([] if case == 'AA' else scene.roles[word]['targeted']),
                        f'Mismatched supplemental photos {branch}')
                params = torch.load(checkpoint, map_location='cuda', weights_only=True)
                render = replay.render(params, pose, camera, size)[0][0]
                gray = cv2.cvtColor(render.clamp(0, 1).mul(255).round().byte().cpu().numpy(), cv2.COLOR_RGB2GRAY)
                crop = cv2.warpPerspective(gray, transform, crop_size)
                ocr = replay.transcript(crop, False)
                if role == 'score':
                    archived = cv2.imread(str(branch / f'{word}_{frame:05d}.png'), cv2.IMREAD_GRAYSCALE)
                    require(np.array_equal(crop, archived), f'Archived score pixels differ {branch}/{frame}')
                    archived_row = next(row for row in replay.read_csv(branch / 'text.csv')
                                        if row['target'] == word and int(row['frame']) == frame)
                    require(ocr == archived_row['ocr'], f'Archived OCR differs {branch}/{frame}')
                render_matched = cv2.warpPerspective(gray, matched, matched_size)
                patches[arm, seed, frame] = (render_matched, ocr)
                save(scene_out / f'{frame}_{seed}_{arm.replace(" ", "_")}.png', crop)
                records.append({
                    'room': scene.name, 'word': word, 'role': role, 'frame': frame, 'seed': seed,
                    'arm': arm, 'source_width_px': width, 'source_height_px': height,
                    'source_ocr': source_ocr, 'render_ocr': ocr, 'cer': replay.cer(ocr, word),
                    'source_edge_retention': compare(source_matched, render_matched),
                    'model_sha256': digest,
                })
                del params
    sheet(scene, word, frames, patches)
    print(scene.name, len(records), 'comparisons', flush=True)
    return records


@torch.inference_mode()
def audit_edge_trial(registration):
    source, matrix, _ = panel.room(19, registration)
    trial_out = ROOT / 'edge_placement_development'
    scene = trial.shared.confirmation.ConfirmationScene(source, trial_out)
    require(read(trial_out / 'protocol.json') == read(matrix / 'protocol.json'), 'Changed source protocol')
    scene.views = {frame: replay.f32(pose) for frame, pose in scene.pose4.items()}
    word = scene.words[0]
    training = scene.roles[word]['targeted']
    release = read(trial_out / 'pre_score_release.json')
    rows = []
    for seed in replay.matrix.SEEDS:
        branch = trial_out / f'seed{seed}/DA'
        receipt_path = replay.matrix.check_file(branch / 'receipt.json', release[str(seed)])
        receipt = read(receipt_path)
        require(receipt['photo_frames'] == training, 'Mismatched supplemental photos')
        model = replay.matrix.check_file(branch / 'model.pt', receipt['sha256']['model.pt'])
        params = torch.load(model, map_location='cuda', weights_only=True)
        for frame in training:
            (pose, camera, _, _), size = scene.photo(word, frame)
            quad = np.float32(scene.records[word][frame]['quad'])
            x, y, _, _ = cv2.boundingRect(quad)
            quad -= [max(0, x - 18), max(0, y - 18)]
            crop_size = tuple(scene.targets[word]['crop_size'])
            transform = cv2.getPerspectiveTransform(quad, rect((0, 0, crop_size[0] - 1, crop_size[1] - 1)))
            render = replay.render(params, pose, camera, size)[0][0]
            gray = cv2.cvtColor(render.clamp(0, 1).mul(255).round().byte().cpu().numpy(), cv2.COLOR_RGB2GRAY)
            crop = cv2.warpPerspective(gray, transform, crop_size)
            save(branch / f'{word}_{frame:05d}_training.png', crop)
            ocr = replay.transcript(crop, False)
            rows.append({'seed': seed, 'frame': frame, 'ocr': ocr, 'exact': int(ocr == word),
                         'cer': replay.cer(ocr, word), 'model_sha256': receipt['sha256']['model.pt']})
        del params
    replay.csv_rows(trial_out / 'training_views.csv', rows)
    print(f'Edge placement training views: {sum(row["exact"] for row in rows)}/6 exact', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--edge-trial', action='store_true', help='Audit training views from the completed probe.')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    registration = read(panel.REGISTRATION)
    if args.edge_trial:
        audit_edge_trial(registration)
    else:
        rows = audit(19, registration) + audit(30, registration)
        replay.csv_rows(OUT / 'comparisons.csv', rows)
