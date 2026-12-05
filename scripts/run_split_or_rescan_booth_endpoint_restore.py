"""Identify which frozen rows recover booth text after replay, without training."""

from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
import torch

import run_split_or_rescan_booth_composited_fit as fitted
import run_split_or_rescan_booth_frozen_replay as replay
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_body_fit import full_patch, score_patch
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, render
from score_split_or_rescan_booth_joint import require
from score_split_or_rescan_stage3 import psnr, read_csv


OUTPUT = replay.OUTPUT.with_name('stage4_booth_right_endpoint_restore_verified_20261201')
ROOM_FRAME = 7795
RESTORES = {'endpoint': (False, False), 'body': (True, False),
            'foreground': (False, True), 'both': (True, True)}


def restored_checkpoint(endpoint, frozen, body, foreground, mode, cap):
    restore_body, restore_foreground = RESTORES[mode]
    require(endpoint.keys() == frozen.keys(), 'Checkpoint schemas differ')
    params = dict(endpoint)
    for name, original in endpoint.items():
        require(original.shape == frozen[name].shape and len(original) == cap,
                f'Unexpected Gaussian budget or shape in {name}')
        rows = torch.cat((body, foreground)) if name == 'opacities' and restore_body and restore_foreground else (
            body if restore_body else foreground if name == 'opacities' and restore_foreground else None)
        if rows is None:
            continue
        result = original.clone()
        result[rows] = frozen[name][rows]
        keep = torch.ones(cap, dtype=torch.bool, device=original.device)
        keep[rows] = False
        require(replay.tight.bit_equal(result[keep], original[keep]) and
                replay.tight.bit_equal(result[rows], frozen[name][rows]), f'Invalid restore of {name}')
        params[name] = result
    return params


def save_png(path, image):
    require(cv2.imwrite(str(path), image), f'Cannot write {path}')


def room_view(booth, params, folder, rgb, mask):
    prediction, _, _ = render(params, booth.views[ROOM_FRAME], booth.ks[ROOM_FRAME], booth.size)
    prediction = prediction[0].clamp(0, 1)
    error = (rgb - prediction).square().mean(dim=-1)
    native = prediction.mul(255).round().byte().cpu().numpy()
    save_png(folder/'room.png', cv2.cvtColor(native, cv2.COLOR_RGB2BGR))
    return psnr(float(error[mask].mean())), psnr(float(error.mean())), error.cpu().numpy()


def room_tiles(seed, mode, original, photos, mask):
    height, width = mask.shape
    for y, ys in enumerate(np.array_split(np.arange(height), 6)):
        for x, xs in enumerate(np.array_split(np.arange(width), 8)):
            tile = np.ix_(ys, xs)
            valid = mask[tile]
            if valid.any():
                control = original[tile][valid]
                targeted = photos[tile][valid]
                yield {'seed': seed, 'mode': mode, 'column': x, 'row': y,
                       'x_start': int(xs[0]), 'x_end_exclusive': int(xs[-1]+1),
                       'y_start': int(ys[0]), 'y_end_exclusive': int(ys[-1]+1),
                       'pixels': int(valid.sum()), 'original_mse': float(control.mean()),
                       'photos_mse': float(targeted.mean()),
                       'summed_mse_increase': float((targeted-control).sum())}


def error_delta(path, original, photos, mask):
    # Fixed signed scale across seeds and restorations. Red means a photo-arm increase.
    signed = np.clip((photos-original)/.08, -1, 1)
    level = (255*(1-np.abs(signed))).round().astype(np.uint8)
    bgr = np.stack((np.where(signed < 0, 255, level), level,
                    np.where(signed > 0, 255, level)), axis=-1).astype(np.uint8)
    bgr[~mask] = 100
    save_png(path, bgr)


@torch.no_grad()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    out = parser.parse_args().output
    out.mkdir(parents=True)
    previous = replay.previous
    archives = (replay.OUTPUT, fitted.OUTPUT, replay.body_fit.OUTPUT)
    for archive in archives:
        previous.check_record(archive)
    previous.OUTPUT = replay.tight.OUTPUT = out
    _, _, _, booth, _, protocol = previous.prepare()
    dev = fitted.development_views(booth, out)
    selection = read(fitted.OUTPUT/'frozen_selection.json')
    suppressions = read(replay.body_fit.OUTPUT/'foreground_selection.json')['seeds']
    freeze(out/'restore_protocol.json', {
        'runner_sha256': sha(Path(__file__)), 'seeds': protocol['seeds'], 'arms': replay.ARMS,
        'gaussians': protocol['gaussians'], 'updates': 0, 'development': list(dev),
        'room_frame': ROOM_FRAME, 'room_scope': 'one frame, archived off-target room mask',
        'modes': RESTORES, 'body_rows': 1282, 'error_delta_clip': .08,
        'archive_verification': {archive.name: sha(archive/'verification.json') for archive in archives},
    })
    rgb = booth.images[ROOM_FRAME].cuda().float()/255.
    mask = booth.room[ROOM_FRAME]
    mask_gpu = torch.from_numpy(mask).cuda()
    save_png(out/'room_source.png', cv2.cvtColor(rgb.mul(255).round().byte().cpu().numpy(), cv2.COLOR_RGB2BGR))
    save_png(out/'room_mask.png', mask.astype(np.uint8)*255)
    crops, rooms, summaries, tiles, comparisons, indices = [], [], [], [], [], {}
    cap = protocol['gaussians']
    for seed in protocol['seeds']:
        source = replay.source(seed, selection[str(seed)])
        frozen = torch.load(source, map_location='cuda', weights_only=True)
        with np.load(replay.tight.source_paths(seed)['allocation']) as allocation:
            body = allocation['right'][:1282].tolist()
            reserved = np.concatenate((allocation['left'], allocation['right']))
        foreground = suppressions[str(seed)]['indices']
        require(len(set(body)) == len(body) == 1282 and len(set(foreground)) == len(foreground) and
                not np.intersect1d(foreground, reserved).size and
                all(0 <= i < cap for i in body + foreground), f'Invalid restored rows for {seed}')
        indices[str(seed)] = {'body': body, 'foreground_opacities': foreground,
                              'foreground_opacity_already_frozen': {}}
        body = torch.tensor(body, device='cuda', dtype=torch.long)
        foreground = torch.tensor(foreground, device='cuda', dtype=torch.long)
        for arm in ('frozen', *replay.ARMS):
            if arm == 'frozen':
                path, endpoint, modes = source, frozen, ('endpoint',)
            else:
                path = replay.OUTPUT/f'seed{seed}'/arm/'model.pt'
                endpoint = torch.load(path, map_location='cuda', weights_only=True)
                modes = RESTORES
                indices[str(seed)]['foreground_opacity_already_frozen'][arm] = replay.tight.bit_equal(
                    endpoint['opacities'][foreground], frozen['opacities'][foreground])
            for mode in modes:
                params = restored_checkpoint(endpoint, frozen, body, foreground, mode, cap)
                folder = out/f'seed{seed}'/arm/mode
                folder.mkdir(parents=True)
                exact = []
                for frame, camera in dev.items():
                    result = score_patch(folder/str(frame), 'right_body', full_patch(params, camera, booth.size), camera)
                    result.pop('mode')
                    crops.append({'seed': seed, 'arm': arm, 'mode': mode, 'frame': frame, **result})
                    if result['ocr_exact']:
                        exact.append(frame)
                if arm == 'frozen':
                    require(exact == selection[str(seed)]['exact_frames'], f'Frozen dev anchor differs for {seed}')
                off_psnr, full_psnr, error = room_view(booth, params, folder, rgb, mask_gpu)
                if mode == 'endpoint':
                    archive_dir = source.parent if arm == 'frozen' else path.parent
                    archived = next(r for r in read_csv(archive_dir/'room.csv') if int(r['frame']) == ROOM_FRAME)
                    require(abs(off_psnr-float(archived['off_target_psnr_db'])) < 1e-4 and
                            abs(full_psnr-float(archived['full_view_psnr_db'])) < 1e-4,
                            f'Archived frame {ROOM_FRAME} score differs for {seed} {arm}')
                rooms.append({'seed': seed, 'arm': arm, 'mode': mode, 'frame': ROOM_FRAME,
                              'off_target_psnr_db': off_psnr, 'full_view_psnr_db': full_psnr,
                              'valid_pixels': int(mask.sum())})
                summaries.append({'seed': seed, 'arm': arm, 'mode': mode, 'exact': len(exact),
                                  'exact_frames': ' '.join(map(str, exact)),
                                  'mean_cer': float(np.mean([r['cer'] for r in crops[-len(dev):]])),
                                  'mean_ssim': float(np.mean([r['ssim'] for r in crops[-len(dev):]]))})
                if arm == 'original':
                    np.save(folder/'room_mse.npy', error)
                if arm == 'photos':
                    original = np.load(out/f'seed{seed}'/'original'/mode/'room_mse.npy')
                    control = next(r for r in rooms if r['seed'] == seed and r['arm'] == 'original' and r['mode'] == mode)
                    comparisons.append({'seed': seed, 'mode': mode, 'frame': ROOM_FRAME,
                                        'photos_minus_original_db': off_psnr-control['off_target_psnr_db']})
                    error_delta(folder/'room_photo_minus_original_mse.png', original, error, mask)
                    tiles.extend(room_tiles(seed, mode, original, error, mask))
                print(f'{seed} {arm} {mode} exact {len(exact)}/{len(dev)} {exact}, room {off_psnr:.6f} dB', flush=True)
    for file, rows in (('body_scores.csv', crops), ('per_endpoint.csv', summaries), ('room_scores.csv', rooms),
                       ('room_photo_vs_original.csv', comparisons), ('room_error_tiles.csv', tiles)):
        csv_rows(out/file, rows)
    require(len(crops) == 108 and len(rooms) == 27 and len(comparisons) == 12, 'Missing diagnostic evaluations')
    write(out/'restored_rows.json', indices)
    write(out/'verification.json', {'status': 'verified', 'sha256': {
        path.relative_to(out).as_posix(): sha(path) for path in sorted(out.rglob('*')) if path.is_file()}})


if __name__ == '__main__':
    main()
