"""Refine all Bookstores thumbnail matches using native RGB and video PTS."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json
from subprocess import check_output

import cv2
import numpy as np

from screen_split_or_rescan_stage5_dl3dv import OUT, SCENE, VIDEO, SIZE, require, source_image
from register_split_or_rescan_stage2 import read, sha, write


def verify(scan_path, output):
    scan = read(scan_path)
    digest = sha(VIDEO)
    require(scan['scene'] == SCENE and scan['video_sha256'] == digest, 'Thumbnail scan refers to another video')
    clocks = json.loads(check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_packets', '-show_streams',
        '-show_entries', 'packet=pts:stream=time_base', '-of', 'json', str(VIDEO),
    ]))
    num, den = map(int, clocks['streams'][0]['time_base'].split('/'))
    # This single video stream has one timestamped packet per decoded frame.
    # Sort PTS to account for HEVC decode order and verify against decoded clocks.
    pts = sorted(int(r['pts']) for r in clocks['packets'])
    require(len(pts) == scan['video_decoded_frames'] and min(np.diff(pts)) > 0, 'Ambiguous presentation timeline')
    records = scan['frames']
    require(scan['strictly_increasing_match'] and [r['frame'] for r in records] == list(range(1, 376)),
            'Thumbnail scan does not cover all registered images in order')
    target = defaultdict(list)
    for row in records:
        index = row['video_frame_index']
        require(abs(row['timestamp_pos_s'] - pts[index] * num / den) < .001,
                f'Thumbnail clock differs from FFprobe frame PTS at {index}')
        for near in range(max(0, index - 2), min(len(pts), index + 3)):
            target[near].append(row['frame'])
    matches = defaultdict(list)
    originals = {}
    cap = cv2.VideoCapture(str(VIDEO))
    print(f'Checking {len(target)} native RGB candidates against {len(pts)} source timestamps', flush=True)
    for index in range(len(pts)):
        require(cap.grab(), f'Video ended before source frame {index}')
        if index not in target:
            continue
        ok, video = cap.retrieve()
        require(ok, f'Could not retrieve source frame {index}')
        require(abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000. - pts[index] * num / den) < .001,
                f'Decoded clock and packet PTS differ at {index}')
        video = cv2.resize(video, SIZE, interpolation=cv2.INTER_AREA)
        for frame in target[index]:
            if frame not in originals:
                originals[frame] = cv2.imread(str(source_image(frame)))
            error = cv2.mean(cv2.absdiff(video, originals[frame]))[:3]
            matches[frame].append((float(np.mean(error)), index))
            if len(matches[frame]) == 5 or index == len(pts) - 1:
                del originals[frame]
        if index and index % 1000 < 5:
            print(f'Checked native candidates through video frame {index}', flush=True)
    require(not cap.grab(), 'Video contains more frames than FFprobe listed')
    cap.release()
    native = []
    for row in records:
        frame = row['frame']
        best, second, *_ = sorted(matches[frame])
        error, index = best
        native.append({
            **row, 'thumb_video_frame_index': row['video_frame_index'], 'video_frame_index': index,
            'timestamp_pos_s': pts[index] * num / den, 'timestamp_fps_s': index / scan['video_fps'],
            'pts_ticks': pts[index], 'rgb_mae_960': error, 'next_rgb_mae_960': second[0],
            'rgb_candidate_count': len(matches[frame]), 'image_sha256': sha(source_image(frame)),
        })
    require(min(np.diff([r['video_frame_index'] for r in native])) > 0, 'Native RGB matches reverse image order')
    require(all(r['rgb_mae_960'] < r['next_rgb_mae_960'] for r in native), 'Native RGB has tied nearest timestamps')
    output.parent.mkdir(parents=True, exist_ok=True)
    record = {
        **scan, 'frames': native, 'pts_time_base': f'{num}/{den}', 'thumbnail_scan_sha256': sha(scan_path),
        'matcher': 'all source frames at 160x90, then +/-2 candidates at 960x540 RGB', 'video_path': str(VIDEO),
        'rgb_max_mae_960': max(r['rgb_mae_960'] for r in native),
        'rgb_min_neighbor_margin': min(r['next_rgb_mae_960'] - r['rgb_mae_960'] for r in native),
        'rgb_index_changes': sum(r['video_frame_index'] != r['thumb_video_frame_index'] for r in native),
        'script_sha256': sha(Path(__file__)),
    }
    require(not output.exists() or read(output) == record, 'Frozen timestamp receipt would change')
    if not output.exists():
        write(output, record)
    print(f'Verified {len(native)} RGB/PTS matches in {output}', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--thumbnail-scan', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=OUT / 'bookstore_video_timestamps.json')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    verify(args.thumbnail_scan, args.output)
