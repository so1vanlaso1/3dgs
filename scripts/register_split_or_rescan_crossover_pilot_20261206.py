"""Register the bounded source queue for the Split-or-Rescan crossover pilot.

Follows the sealed source-first intake selection procedure
(scripts/register_stage5_source_first_20261205.py) with the frozen venue
exclusions of stage5-amendment-01 (venue_exclusions.json), every scene sealed
in any JSON receipt under results/split_or_rescan, every scene directory
already downloaded under data/stage5_public_20261202, and the previously
dispositioned candidates.

The queue is written once, before any candidate video is inspected. It is
never overwritten; a correction requires a new dated registration.

Protocol: docs/SPLIT_OR_RESCAN_CROSSOVER_PILOT_HANDOFF.md (6 December 2026).
"""

import hashlib
import json
import re
import runpy
from datetime import datetime, timezone
from pathlib import Path

BASE = Path('results/split_or_rescan')
OUT_DIR = BASE / 'crossover_pilot_20261206'
OUT = OUT_DIR / 'registration.json'
CATALOGUE = BASE / 'stage5_two_scale_fresh_intake_20261204/catalogue.html'
CATALOGUE_LOADER = CATALOGUE.parent / 'venue_catalogue_20261205.py'
VENUE_EXCLUSIONS = BASE / 'stage5_development_first_amendment_20261205/venue_exclusions.json'
VIDEO_BUCKETS = Path('data/stage5_public_20261202/dl3dv_closeup/video_buckets.json')
VIDEO_REPO = 'DL3DV/DL3DV-ALL-video'
VIDEO_REVISION = '7c8efaed9584be7326a2acb1a3bc274501aa8657'
CATEGORIES = ['Bookstores', 'Supermarkets', 'Electorical-Store', 'Clothing-Stores',
              'Museums', 'Art-Galleries']
PER_CATEGORY = 2
CACHE_ROOTS = [Path('data/stage5_public_20261202/dl3dv_closeup'),
               Path('data/stage5_public_20261202/dl3dv_closeup_previews'),
               Path('data/stage5_public_20261202/dl3dv_replacement_previews')]
HEX64 = re.compile(r'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sealed_scenes(catalog_scenes):
    """Catalog scene identifiers sealed in any program receipt.

    The receipt scan follows the registered precedent (every 64-hex token in
    any JSON under results/split_or_rescan or docs/STAGE5*.json) but only
    catalog scene identifiers enter the exclusion set; arbitrary 64-hex file
    digests are recorded as a conservative scan count, not as venues.
    """
    seen = {}
    raw_hits = set()
    for path in sorted(BASE.rglob('*.json')) + sorted(Path('docs').glob('STAGE5*.json')):
        try:
            text = path.read_text(encoding='utf-8')
        except (UnicodeError, OSError):
            continue
        for token in HEX64.findall(text):
            raw_hits.add(token)
            if token in catalog_scenes:
                seen.setdefault(token, []).append(path.as_posix())
    return seen, raw_hits


def downloaded_scenes():
    """Scene directories already fetched for earlier screening or panels."""
    downloaded = {}
    for root in CACHE_ROOTS:
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if re.fullmatch(r'[a-f0-9]{64}', entry.name):
                downloaded[entry.name] = entry.as_posix()
    return downloaded


def main():
    if OUT.exists():
        raise SystemExit('Registration already exists; do not overwrite it.')

    rows = runpy.run_path(str(CATALOGUE_LOADER))['rows']
    venue = json.loads(VENUE_EXCLUSIONS.read_text(encoding='utf-8'))
    catalog_scenes = {r[0] for r in rows}
    sealed, raw_hits = sealed_scenes(catalog_scenes)
    downloaded = downloaded_scenes()
    buckets = json.loads(VIDEO_BUCKETS.read_text(encoding='utf-8'))

    excluded = set(venue['scenes']) | set(sealed) | set(downloaded)
    exclusion_ledger = []
    for scene in sorted(excluded):
        reasons = []
        if scene in venue['scenes']:
            reasons.append('venue_exclusions.json (stage5-amendment-01)')
        if scene in sealed:
            reasons.append('sealed in program JSON receipts')
        if scene in downloaded:
            reasons.append('already downloaded under data/stage5_public_20261202')
        exclusion_ledger.append({
            'scene': scene,
            'reasons': reasons,
            'receipts': sealed.get(scene, [])[:6],
        })

    chosen = {}
    for category in CATEGORIES:
        pool = [r for r in rows if r[2] == 'bd' and r[6] == category and r[0] not in excluded]
        if len(pool) < PER_CATEGORY:
            raise SystemExit(f'Category {category} has only {len(pool)} unseen bounded rows.')
        chosen[category] = pool[:PER_CATEGORY]

    queue = []
    for i in range(PER_CATEGORY):
        for category in CATEGORIES:
            row = chosen[category][i]
            scene, resolution = row[0], row[1]
            video_path = f'{resolution}/{scene}/video.mp4'
            bucket = f'{resolution}/{scene}'
            if buckets.get(scene) != bucket:
                raise SystemExit(f'{scene}: catalogue video path {video_path} disagrees with '
                                 f'video_buckets.json {buckets.get(scene)}')
            queue.append({
                'rank': len(queue) + 1,
                'scene': scene,
                'category': category,
                'resolution': resolution,
                'video_path': video_path,
                'metadata': {'surface': row[3], 'transparency': row[4],
                             'light': row[5], 'super_category': row[7],
                             'device': row[8] if len(row) > 8 else None},
            })

    record = {
        'protocol': 'docs/SPLIT_OR_RESCAN_CROSSOVER_PILOT_HANDOFF.md',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'catalogue': CATALOGUE.as_posix(),
        'catalogue_sha256': sha(CATALOGUE),
        'video_repo': VIDEO_REPO,
        'video_revision': VIDEO_REVISION,
        'selection': ('Two bounded unseen catalogue IDs per category in catalogue order, '
                      'interleaved in listed category order. Unseen means absent from '
                      'venue_exclusions.json, absent from every 64-hex identifier sealed in any '
                      'JSON receipt under results/split_or_rescan or docs/STAGE5*.json, and '
                      'absent from every scene directory already downloaded under '
                      'data/stage5_public_20261202. This excludes the archived crossover '
                      'examples (December 4 two-room panel) and the December 6 development rooms '
                      '(rank04, rank06) by construction. Physical venue duplicates are rejected '
                      'at screening under requirement 10 even under a different scene id.'),
        'exclusions': {
            'venue_exclusions_path': VENUE_EXCLUSIONS.as_posix(),
            'venue_exclusions_sha256': sha(VENUE_EXCLUSIONS),
            'venue_exclusions_scene_count': len(venue['scenes']),
            'catalog_scenes_sealed_in_receipts': len(sealed),
            'downloaded_scene_count': len(downloaded),
            'total_excluded_scenes': len(excluded),
            'receipt_scan': ('Every 64-hex token in every JSON under results/split_or_rescan and '
                             'docs/STAGE5*.json was scanned; the raw distinct token count is '
                             f'{len(raw_hits)}. Only tokens that are catalogue scene identifiers '
                             'enter the exclusion set and ledger; other tokens are file digests '
                             'and can never be queue candidates.'),
            'ledger': exclusion_ledger,
        },
        'screen': ('In queue order: fetch the registered video, record its sha256, dimensions, '
                   'fps and frame count, build a contact sheet and run the registered sampled-frame '
                   'word survey. Identify two distinct static fixtures, each with two targeted '
                   'close-pass photographs and three physically distinct held-out scoring views, '
                   'exact native-crop OCR reads at every role view, stable surrounding landmarks '
                   'in footage outside the complete close pass, and a physical interior distinct '
                   'from every previously used room. Only then fit the map from fit-only views '
                   'and check tracks, localization, context, view separation and pose deduplication. '
                   'Disposition each failed candidate with its first unmet criterion; never retry a '
                   'dispositioned candidate. Stop at the first fully qualified room.'),
        'qualification_requirements': {
            'source': ('stage5-amendment-01-development-first-20261205 section 3 (frozen), '
                       'adapted for the pilot; changes are marked and recorded for review '
                       'before sealing, per the handoff.'),
            'rules': [
                {'id': 1, 'rule': 'Two physically distinct static fixtures per room.', 'change': None},
                {'id': 2, 'rule': ('Per fixture: exactly two targeted close-pass photographs and '
                                   'three physically distinct held-out scoring views; at least '
                                   'five exact native English OCR reads per fixture across those '
                                   'distinct views (two targeted, three scoring); transcripts '
                                   'established by cross-view consensus.'),
                 'change': ('Frozen rule required two targeted and two scoring views with >=4 '
                            'reads. The pilot handoff requires three held-out poses per target '
                            '(nine paired observations per target); the read floor rises to five '
                            'because every role view must carry an exact read.')},
                {'id': 3, 'rule': ('Word region identifiable by stable landmarks outside the '
                                   'fixture complete close pass.'), 'change': None},
                {'id': 4, 'rule': ('Fit-only map with close passes withheld: one registered '
                                   'component, >=10,000 tracks <=2 px.'), 'change': None},
                {'id': 5, 'rule': ('Every held-out role and context view localized with >=30 '
                                   'inliers; homography p90 <=1.25 px; projected-quad median '
                                   'error <=3 px.'), 'change': None},
                {'id': 6, 'rule': ('Width separation: minimum targeted width > 1.1 x maximum fit '
                                   'width.'),
                 'change': ('Frozen rule also compared against maximum wide width; the pilot has '
                            'no wide arm and no wide role, so the wide term is dropped.')},
                {'id': 7, 'rule': ('View separation: every role pair and role/fit pair satisfies '
                                   'angle > 2 deg or relative baseline > 4% or perceptual-hash '
                                   'distance > 4. Pilot addition: adjacent video frames and '
                                   'near-duplicate poses count once; the frozen adjacency rule is '
                                   'registered in pose_separation_rule.json before application.'),
                 'change': 'Pilot adds the handoff adjacency/deduplication requirement.'},
                {'id': 8, 'rule': ('Exactly 25 primary context views frozen by the registered '
                                   'even-interval coverage rule (keep indices round(i*(n-1)/24)), '
                                   'disjoint from fit/roles/close passes; unique image hashes '
                                   'across all observed frames.'), 'change': None},
                {'id': 9, 'rule': ('A common fit reference frame exists; fixtures ordered '
                                   'left-to-right by mean projected u in it (incidence > 0.12, '
                                   'positive depth, full quad inside the image).'), 'change': None},
                {'id': 10, 'rule': ('Venue independence: physical interior distinct from both '
                                    'December 6 development rooms, every previously scored or '
                                    'developed room, and every archived crossover example; '
                                    'duplicate check by venue, source identifiers and available '
                                    'metadata.'), 'change': None},
                {'id': 11, 'rule': ('All dispositions, roles and evidence hashes sealed before '
                                    'any reconstruction score opens.'), 'change': None},
            ],
            'pilot_additions': [
                ('Role manifest lists core originals, extra originals, targeted A, targeted B and '
                 'score views with source id, frame, timestamp, pose id, target id, split role and '
                 'hashes; near-duplicate frames and pose clusters sit on one side of the fit/score '
                 'boundary; separate capture traversals and measured timing status are documented.'),
                ('One common set of score frames and crops for all arms; score-view RGB, OCR '
                 'results and crops stay out of training, target selection, registration fitting '
                 'and recipe tuning.'),
                ('Warm-checkpoint training manifest is checked against the proposed score frames '
                 'and their neighboring bursts before warm states are used (seal-time gate).'),
                ('Split parent and donor inventory is checked against the frozen recipe on all '
                 'three warm states (16 redirected parents and matched donors per word per seed; '
                 'seal-time gate).'),
                ('Designate A (split candidate) from readable original training views, usable '
                 'coverage and a warm-render deficit on authorized development views; designate B '
                 '(RGB candidate) from weaker original support and a measurable gain in the two '
                 'targeted photos (stroke sampling or angle). The ranking or tie-break is defined '
                 'from fit-only evidence before candidate recipes are evaluated. The warm-render '
                 'deficit is a seal-time confirmation; the CPU designation is a registered '
                 'hypothesis.'),
                ('180-second action limit per seed charging intervention-specific preparation and '
                 'replay; capture seconds recorded separately.'),
                ('Frozen OCR evaluator, normalization, transcript, edit distance, crop and view '
                 'identities registered before scoring.'),
            ],
        },
        'attempt_limit': len(queue),
        'attempt_limit_rule': ('One pre-registered batch of at most 12 candidates. Continuation '
                               'beyond the limit requires a new dated registration; it is never '
                               'automatic.'),
        'first_qualified_room_rule': ('The first candidate in the frozen order passing every '
                                      'requirement becomes the pilot room; screening stops '
                                      'immediately; its roles are sealed; it may not be replaced '
                                      'after qualification or after any reconstruction score is '
                                      'opened.'),
        'queue': queue,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(OUT)
    print('sha256', sha(OUT))
    print('excluded scenes:', len(excluded))
    for row in queue:
        print(row['rank'], row['scene'][:12], row['category'], row['resolution'])


if __name__ == '__main__':
    main()
