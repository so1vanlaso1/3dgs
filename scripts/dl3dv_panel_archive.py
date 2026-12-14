"""Download DL3DV-Closeup queue scenes cleanly on D: and verify MP4 frame/PTS timestamps."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
from pathlib import Path
from subprocess import check_output

import cv2
import numpy as np

from register_split_or_rescan_stage2 import read, sha, write


DATA_ROOT = Path('data/stage5_public_20261202/dl3dv_closeup')
PREVIEW_ROOT = Path('data/stage5_public_20261202/dl3dv_closeup_previews')
HF_CACHE = DATA_ROOT / '.cache/huggingface'
SIZE = (960, 540)
THUMB_SIZE = (160, 90)


def _hf_api():
    os.environ.setdefault('HF_HUB_CACHE', str((HF_CACHE / 'hub').resolve()))
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
    from huggingface_hub import HfApi
    return HfApi()


def video_bucket_map():
    index_path = DATA_ROOT / 'video_buckets.json'
    if index_path.exists():
        return read(index_path)
    api = _hf_api()
    buckets = {}
    for k in [f'{i}K' for i in range(1, 12)]:
        for item in api.list_repo_tree('DL3DV/DL3DV-ALL-video', path_in_repo=k, repo_type='dataset'):
            buckets[item.path.split('/')[-1]] = item.path
    write(index_path, buckets)
    return buckets


def _download_one(repo_id, path_in_repo, dest):
    if dest.exists():
        return dest
    os.environ.setdefault('HF_HUB_CACHE', str((HF_CACHE / 'hub').resolve()))
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
    from huggingface_hub import hf_hub_download
    cached = hf_hub_download(repo_id, path_in_repo, repo_type='dataset')
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached, dest)
    return dest


def frame_entries(tf):
    pairs = []
    for fr in tf['frames']:
        name = Path(fr['file_path']).name
        num = int(name.replace('frame_', '').replace('.png', ''))
        pairs.append((num, name))
    return sorted(pairs)


def download_preview(scene, max_thumbs=16):
    """Download transforms.json and up to max_thumbs images_8 previews cleanly via direct hf_hub_download."""
    out = PREVIEW_ROOT / scene
    out.mkdir(parents=True, exist_ok=True)
    buckets = video_bucket_map()
    vid_path = buckets.get(scene)
    tf_dst = _download_one('DL3DV/DL3DV-Benchmark', f'{scene}/nerfstudio/transforms.json', out / 'transforms.json')
    tf = read(tf_dst)
    entries = frame_entries(tf)
    picks = [entries[i] for i in sorted(set(np.linspace(0, len(entries) - 1, min(max_thumbs, len(entries)), dtype=int).tolist()))]
    jobs = [('DL3DV/DL3DV-Benchmark', f'{scene}/nerfstudio/images_8/{name}',
             out / 'images_8' / name) for _, name in picks]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda args: _download_one(*args), jobs))
    sheet_imgs = []
    for idx, name in picks:
        dst = out / 'images_8' / name
        im = cv2.imread(str(dst))
        if im is not None:
            im = cv2.resize(im, (320, 180), interpolation=cv2.INTER_AREA)
            cv2.putText(im, f'#{idx}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            sheet_imgs.append(im)
    if sheet_imgs:
        cols = 4
        rows = (len(sheet_imgs) + cols - 1) // cols
        while len(sheet_imgs) < rows * cols:
            sheet_imgs.append(np.zeros_like(sheet_imgs[0]))
        grid = np.vstack([np.hstack(sheet_imgs[r * cols:(r + 1) * cols]) for r in range(rows)])
        cv2.imwrite(str(out / 'contact_sheet.jpg'), grid)
    info = {'scene': scene, 'frames': len(entries), 'frame_min': entries[0][0], 'frame_max': entries[-1][0],
            'w': tf.get('w'), 'h': tf.get('h'), 'video_repo_path': vid_path}
    write(out / 'preview_info.json', info)
    return info


def download_full_scene(scene):
    """Download nerfstudio transforms.json, images_4, colmap sparse/0 (no database.db), and raw video.mp4."""
    buckets = video_bucket_map()
    vid_rel = buckets.get(scene)
    if not vid_rel:
        raise RuntimeError(f'No video in DL3DV-ALL-video for {scene}')
    scene_dir = DATA_ROOT / scene
    ns_dir = scene_dir / 'nerfstudio'
    tf_dst = _download_one('DL3DV/DL3DV-Benchmark', f'{scene}/nerfstudio/transforms.json', ns_dir / 'transforms.json')
    tf = read(tf_dst)
    entries = frame_entries(tf)
    jobs = [
        ('DL3DV/DL3DV-Benchmark', f'{scene}/nerfstudio/colmap/sparse/0/{fn}', ns_dir / f'colmap/sparse/0/{fn}')
        for fn in ('cameras.bin', 'images.bin', 'points3D.bin')
    ] + [
        ('DL3DV/DL3DV-Benchmark', f'{scene}/nerfstudio/images_4/{name}', ns_dir / f'images_4/{name}')
        for _, name in entries
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda args: _download_one(*args), jobs))
    bucket = vid_rel.split('/')[0]
    vid_dst = scene_dir / f'raw_video/{bucket}/{scene}/video.mp4'
    _download_one('DL3DV/DL3DV-ALL-video', f'{vid_rel}/video.mp4', vid_dst)
    write(scene_dir / 'video_source.json', {'repo': 'DL3DV/DL3DV-ALL-video', 'path_in_repo': f'{vid_rel}/video.mp4', 'local_video': str(vid_dst)})
    return scene_dir, vid_dst


def find_video_path(scene):
    scene_dir = DATA_ROOT / scene
    vsrc = scene_dir / 'video_source.json'
    if vsrc.exists():
        return Path(read(vsrc)['local_video'])
    hits = list((scene_dir / 'raw_video').glob(f'*/{scene}/video.mp4'))
    if not hits:
        raise FileNotFoundError(f'Missing video.mp4 under {scene_dir / "raw_video"}')
    return hits[0]


def verify_scene_timestamps(scene):
    """Match all registered images_4 frames to raw video.mp4 PTS via 160x90 DP/greedy + +/-2 960x540 RGB."""
    scene_dir = DATA_ROOT / scene
    out = scene_dir / 'video_timestamps.json'
    ns_dir = scene_dir / 'nerfstudio'
    tf = read(ns_dir / 'transforms.json')
    entries = frame_entries(tf)
    n_frames = len(entries)
    video = find_video_path(scene)
    video_sha = sha(video)
    if out.exists():
        cached = read(out)
        if cached.get('video_sha256') == video_sha and cached.get('registered_frames') == n_frames and cached.get('strictly_increasing_match'):
            return out

    clocks = json.loads(check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_packets', '-show_streams',
        '-show_entries', 'packet=pts:stream=time_base,r_frame_rate,avg_frame_rate', '-of', 'json', str(video),
    ]))
    num, den = map(int, clocks['streams'][0]['time_base'].split('/'))
    pts = sorted(int(r['pts']) for r in clocks['packets'])
    if len(pts) < n_frames or min(np.diff(pts)) <= 0:
        raise ValueError(f'{scene}: ambiguous packet PTS timeline (packets={len(pts)}, frames={n_frames})')

    # Decode all video frames once at 160x90 grayscale
    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    thumbs = []
    pos_ms = []
    while len(thumbs) < len(pts):
        ok, frame = cap.read()
        if not ok:
            break
        pos_ms.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
        g = cv2.cvtColor(cv2.resize(frame, THUMB_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        thumbs.append(g)
    cap.release()
    if len(thumbs) != len(pts):
        raise ValueError(f'{scene}: decoded {len(thumbs)} frames != {len(pts)} PTS packets')
    thumb_arr = np.stack(thumbs).astype(np.int16)  # (V, 90, 160)
    V = len(thumbs)

    # Load all registered images_4 at 160x90 grayscale
    reg_thumbs = []
    for _, name in entries:
        img_p = ns_dir / 'images_4' / name
        im = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        if im is None or im.shape != SIZE[::-1]:
            raise ValueError(f'{scene}: bad image_4 at {img_p}')
        reg_thumbs.append(cv2.resize(im, THUMB_SIZE, interpolation=cv2.INTER_AREA).astype(np.int16))
    reg_arr = np.stack(reg_thumbs)  # (N, 90, 160)

    # Compute cost matrix (N, V) cleanly in chunks and solve monotonic DP matching (N strictly increasing in 0..V-1)
    cost = np.empty((n_frames, V), dtype=np.float32)
    flat_v = thumb_arr.reshape(V, -1)
    for i in range(n_frames):
        diff = np.abs(flat_v - reg_arr[i].ravel()[None, :])
        cost[i] = diff.mean(axis=1)

    dp = np.full((n_frames, V), np.inf, dtype=np.float64)
    back = np.full((n_frames, V), -1, dtype=np.int32)
    dp[0] = cost[0]
    for i in range(1, n_frames):
        best_val = np.inf
        best_idx = -1
        for v in range(i, V - (n_frames - 1 - i)):
            if dp[i - 1, v - 1] < best_val:
                best_val = dp[i - 1, v - 1]
                best_idx = v - 1
            dp[i, v] = best_val + float(cost[i, v])
            back[i, v] = best_idx
    end_v = int(np.argmin(dp[n_frames - 1]))
    thumb_match = [0] * n_frames
    cur = end_v
    for i in range(n_frames - 1, -1, -1):
        thumb_match[i] = cur
        cur = int(back[i, cur])
    if any(thumb_match[i] >= thumb_match[i + 1] for i in range(n_frames - 1)):
        raise ValueError(f'{scene}: non-increasing DP thumbnail match')

    # Native 960x540 RGB +/-2 verification + PTS check
    target = defaultdict(list)
    frame_to_idx = {}
    for i, idx in enumerate(thumb_match):
        f, name = entries[i]
        frame_to_idx[f] = i
        for near in range(max(0, idx - 2), min(V, idx + 3)):
            target[near].append((f, name))
    matches = defaultdict(list)
    originals = {}
    cap = cv2.VideoCapture(str(video))
    for v_idx in range(V):
        if not cap.grab():
            raise ValueError(f'{scene}: video grab ended early at {v_idx}')
        if v_idx not in target:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            raise ValueError(f'{scene}: failed retrieve at {v_idx}')
        pos_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        pts_rel_s = (pts[v_idx] - pts[0]) * num / den
        if abs(pos_s - pts[v_idx] * num / den) >= 0.005 and abs(pos_s - pts_rel_s) >= 0.005:
            raise ValueError(f'{scene}: decoder clock {pos_s} differs from packet PTS at {v_idx}')
        resized = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
        for f, name in target[v_idx]:
            img_p = ns_dir / 'images_4' / name
            if f not in originals:
                originals[f] = cv2.imread(str(img_p))
            err = float(np.mean(cv2.mean(cv2.absdiff(resized, originals[f]))[:3]))
            matches[f].append((err, v_idx))
            i = frame_to_idx[f]
            if len(matches[f]) == len([x for x in range(max(0, thumb_match[i] - 2), min(V, thumb_match[i] + 3))]):
                del originals[f]
    cap.release()

    native = []
    for i, (f, name) in enumerate(entries):
        img_p = ns_dir / 'images_4' / name
        sorted_cands = sorted(matches[f])
        best_err, best_v = sorted_cands[0]
        second_err = sorted_cands[1][0] if len(sorted_cands) > 1 else 999.0
        native.append({
            'frame': f,
            'file_name': name,
            'video_frame_index': int(best_v),
            'thumb_video_frame_index': int(thumb_match[i]),
            'thumb_mae': float(cost[i, thumb_match[i]]),
            'timestamp_pos_s': float(pts[best_v] * num / den),
            'timestamp_fps_s': float(best_v / fps) if fps > 0 else None,
            'pts_ticks': int(pts[best_v]),
            'rgb_mae_960': float(best_err),
            'next_rgb_mae_960': float(second_err),
            'rgb_candidate_count': len(sorted_cands),
            'image_sha256': sha(img_p),
        })

    if min(np.diff([r['video_frame_index'] for r in native])) <= 0:
        raise ValueError(f'{scene}: native RGB matches reverse or duplicate frame order')
    if not all(r['rgb_mae_960'] < r['next_rgb_mae_960'] for r in native):
        raise ValueError(f'{scene}: tied nearest RGB candidates')

    payload = {
        'scene': scene,
        'video_path': str(video),
        'video_sha256': video_sha,
        'video_fps': fps,
        'video_decoded_frames': V,
        'registered_frames': n_frames,
        'pts_time_base': f'{num}/{den}',
        'strictly_increasing_match': True,
        'max_thumb_mae': float(max(r['thumb_mae'] for r in native)),
        'rgb_max_mae_960': float(max(r['rgb_mae_960'] for r in native)),
        'rgb_min_neighbor_margin': float(min(r['next_rgb_mae_960'] - r['rgb_mae_960'] for r in native)),
        'rgb_index_changes': sum(r['video_frame_index'] != r['thumb_video_frame_index'] for r in native),
        'matcher': 'all source frames at 160x90 monotonic DP, then +/-2 candidates at 960x540 RGB',
        'script_sha256': sha(Path(__file__)),
        'frames': native,
    }
    write(out, payload)
    print(f'Verified {scene[:12]}: {n_frames}/{V} frames, max_thumb={payload["max_thumb_mae"]:.2f}, '
          f'max_rgb={payload["rgb_max_mae_960"]:.2f}, min_margin={payload["rgb_min_neighbor_margin"]:.3f}', flush=True)
    return out


if __name__ == '__main__':
    cv2.setNumThreads(2)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preview', 'download', 'verify-timestamps'])
    parser.add_argument('--scene', required=True)
    parser.add_argument('--thumbs', type=int, default=24)
    args = parser.parse_args()
    if args.action == 'preview':
        print(json.dumps(download_preview(args.scene, args.thumbs), indent=2))
    elif args.action == 'download':
        sdir, vpath = download_full_scene(args.scene)
        print(sdir, vpath)
    elif args.action == 'verify-timestamps':
        print(verify_scene_timestamps(args.scene))
