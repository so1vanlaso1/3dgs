"""Build a source-only Stage 5 queue and fetch its pinned benchmark inputs."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil

import cv2
import numpy as np

import dl3dv_panel_archive as archive
from register_split_or_rescan_stage2 import read, sha, write


BENCHMARK = 'DL3DV/DL3DV-Benchmark'
BENCHMARK_REV = '9684e8382278c5e18173c1e72bd246daf2874539'
VIDEO_REPO = 'DL3DV/DL3DV-ALL-video'
VIDEO_REV = '7c8efaed9584be7326a2acb1a3bc274501aa8657'
OLD_QUEUE = Path('docs/STAGE5_TIMED_PANEL_20261202_QUEUE.json')
QUEUE = Path('docs/STAGE5_TIMED_PANEL_V2_20261202_QUEUE.json')
LOCK = Path('docs/STAGE5_TIMED_PANEL_V2_20261202_LOCK.json')
PREVIEWS = archive.PREVIEW_ROOT.parent / 'dl3dv_replacement_previews'
SALT = 'Split or Rescan Stage 5 replacement 2026-12-02'
LABEL_PRIORITY = (
    'Bookstores', 'Library', 'Museums', 'Art-Galleries', 'Supermarkets',
    'Pharmacies', 'Electorical-Store', 'Shopping-Malls', 'Clothing-Stores',
)
KNOWN_OTHER = (
    '06da796666297fe4c683c231edf56ec00148a6a52ab5bb159fe1be31f53a58df',
    '032dee9fb0a8bc1b90871dc5fe950080d0bcd3caf166447f44e60ca50ac04ec7',
    '0569e83fdc248a51fc0ab082ce5e2baff15755c53c207f545e6d02d91f01d166',
    '07d9f9724ca854fae07cb4c57d7ea22bf667d5decd4058f547728922f909956b',
)


def hf_copy(repo, revision, name, dest):
    if dest.is_file():
        return
    from huggingface_hub import hf_hub_download
    cached = Path(hf_hub_download(repo, name, repo_type='dataset', revision=revision,
                                  cache_dir=archive.HF_CACHE / 'hub'))
    dest.parent.mkdir(parents=True, exist_ok=True)
    staged = dest.with_name(dest.name + '.part')
    try:
        os.link(cached, staged)
    except OSError:
        shutil.copy2(cached, staged)
    staged.replace(dest)


def cached_ids(directory):
    return {entry.name for entry in directory.iterdir() if re.fullmatch('[a-f0-9]{64}', entry.name)}


def build_queue(metadata):
    if LOCK.exists():
        raise ValueError('Replacement intake is already registered')
    old = read(OLD_QUEUE)
    prior_panel = {row['scene'] for row in old['screen_in_order'] + old['known_exclusions']}
    known = set(KNOWN_OTHER) | prior_panel | cached_ids(archive.DATA_ROOT) | cached_ids(archive.PREVIEW_ROOT)
    buckets = read(archive.DATA_ROOT / 'video_buckets.json')
    order = {label: index for index, label in enumerate(LABEL_PRIORITY)}
    with metadata.open(encoding='utf-8-sig', newline='') as stream:
        sources = list(csv.DictReader(stream))
    ordered, excluded = [], []
    for row in sources:
        scene = row['hash']
        if row['environment'] != 'bounded':
            continue
        entry = {'scene': scene, 'benchmark_label': row['scene']}
        if scene in known or scene not in buckets:
            entry['reason'] = 'prior project payload' if scene in known else 'no exact scene ID in source-video index'
            excluded.append(entry)
            continue
        entry['video_path'] = f'{buckets[scene]}/video.mp4'
        ordered.append(entry)
    ordered.sort(key=lambda row: (
        order.get(row['benchmark_label'], len(order)),
        sha256(f"{SALT}\n{row['scene']}".encode()).hexdigest(), row['scene'],
    ))
    for rank, row in enumerate(ordered, 1):
        row['rank'] = rank
    write(QUEUE, {
        'benchmark_repo': BENCHMARK, 'benchmark_revision': BENCHMARK_REV,
        'benchmark_metadata_path': metadata.as_posix(), 'benchmark_metadata_sha256': sha(metadata),
        'video_repo': VIDEO_REPO, 'video_revision': VIDEO_REV,
        'video_index_sha256': sha(archive.DATA_ROOT / 'video_buckets.json'),
        'label_priority': LABEL_PRIORITY, 'rank_salt': SALT, 'first_qualified_rooms': 6,
        'included_bounded_rooms': len(ordered), 'excluded_bounded_rooms': excluded,
        'screen_in_order': ordered,
    })
    print(f'{len(ordered)} bounded candidates with matched video indexes; {len(excluded)} bounded exclusions.')


def get_entries():
    lock = read(LOCK)
    for path, digest in lock['sha256'].items():
        if sha(Path(path)) != digest:
            raise ValueError(f'Frozen dependency changed: {path}')
    return read(QUEUE)['screen_in_order']


def scene_metadata(entry, root):
    scene = entry['scene']
    tf = root / 'transforms.json'
    hf_copy(BENCHMARK, BENCHMARK_REV, f'{scene}/nerfstudio/transforms.json', tf)
    return archive.frame_entries(read(tf))


def preview(entry):
    scene = entry['scene']
    out = PREVIEWS / scene
    frames = scene_metadata(entry, out)
    count = min(24, len(frames))
    indices = sorted(set(np.linspace(0, len(frames) - 1, count, dtype=int).tolist()))
    picks = [frames[index] for index in indices]

    def sample(pick):
        frame, name = pick
        image_path = out / 'images_8' / name
        hf_copy(BENCHMARK, BENCHMARK_REV, f'{scene}/nerfstudio/images_8/{name}', image_path)
        source = cv2.imread(str(image_path))
        if source is None:
            raise ValueError(f'Bad preview file {image_path}')
        tile = cv2.resize(source, (280, 158), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (122, 22), (0, 0, 0), -1)
        cv2.putText(tile, f"{entry['rank']:02d} / {frame:04d}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (255, 255, 255), 1, cv2.LINE_AA)
        return tile

    with ThreadPoolExecutor(max_workers=8) as pool:
        tiles = list(pool.map(sample, picks))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    if not cv2.imwrite(str(out / 'contact_sheet.jpg'), sheet):
        raise ValueError(f'Could not write contact sheet for {scene}')
    write(out / 'preview_info.json', {
        **entry, 'registered_frames': len(frames), 'preview_frames': [frame for frame, _ in picks],
        'transform_sha256': sha(out / 'transforms.json'), 'contact_sheet_sha256': sha(out / 'contact_sheet.jpg'),
    })
    print(f"{entry['rank']:02d} {scene[:12]} {entry['benchmark_label']}: {len(picks)} previews.",
          flush=True)


def download(entry, archive_files):
    scene = entry['scene']
    scene_dir = archive.DATA_ROOT / scene
    ns = scene_dir / 'nerfstudio'
    frames = scene_metadata(entry, ns)
    jobs = [f'images_4/{name}' for _, name in frames]
    if archive_files:
        jobs.extend(f'colmap/sparse/0/{name}' for name in ('cameras.bin', 'images.bin', 'points3D.bin'))

    def source(relative):
        hf_copy(BENCHMARK, BENCHMARK_REV, f'{scene}/nerfstudio/{relative}', ns / relative)

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(source, jobs))
    if archive_files:
        video = scene_dir / 'raw_video' / entry['video_path']
        hf_copy(VIDEO_REPO, VIDEO_REV, entry['video_path'], video)
        write(scene_dir / 'video_source.json', {
            'repo': VIDEO_REPO, 'revision': VIDEO_REV, 'path_in_repo': entry['video_path'], 'local_video': str(video),
        })
    print(f"{entry['rank']:02d} {scene[:12]}: {len(frames)} registered images"
          f"{', sparse COLMAP and source video' if archive_files else ''}.", flush=True)


def main():
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
    cv2.setNumThreads(2)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('build-queue', 'preview', 'images', 'download', 'timestamps'))
    parser.add_argument('--ranks', type=int, nargs='+')
    parser.add_argument('--metadata', type=Path)
    args = parser.parse_args()
    if args.command == 'build-queue':
        build_queue(args.metadata)
        return
    entries = {entry['rank']: entry for entry in get_entries()}
    if not args.ranks or not set(args.ranks) <= set(entries):
        parser.error('Provide valid queue ranks')
    for rank in sorted(set(args.ranks)):
        entry = entries[rank]
        if args.command == 'preview':
            preview(entry)
        elif args.command == 'timestamps':
            archive.verify_scene_timestamps(entry['scene'])
        else:
            download(entry, args.command == 'download')


if __name__ == '__main__':
    main()
