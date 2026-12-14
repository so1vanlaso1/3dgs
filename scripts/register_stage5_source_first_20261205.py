"""Register an ordered source-first intake using the archived catalogue only."""
import hashlib
import json
import re
import runpy
from datetime import datetime, timezone
from pathlib import Path

base = Path('results/split_or_rescan')
out = base / 'stage5_source_first_intake_20261205' / 'registration.json'
if out.exists():
    raise SystemExit('Registration already exists; do not overwrite it.')
catalogue = base / 'stage5_two_scale_fresh_intake_20261204/catalogue.html'
rows = runpy.run_path(str(catalogue.parent / 'venue_catalogue_20261205.py'))['rows']
seen = set()
for path in list(base.rglob('*.json')) + list(Path('docs').glob('STAGE5*.json')):
    if 'stage5_source_first_intake_20261205' in str(path):
        continue
    try:
        seen.update(re.findall(r'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])', path.read_text(encoding='utf-8')))
    except (UnicodeError, OSError):
        pass
categories = ['Bookstores', 'Supermarkets', 'Electorical-Store', 'Clothing-Stores', 'Museums', 'Art-Galleries']
chosen = {c: [r for r in rows if r[2] == 'bd' and r[6] == c and r[0] not in seen][:2] for c in categories}
assert all(len(v) == 2 for v in chosen.values())
queue = []
for i in range(2):
    for category in categories:
        row = chosen[category][i]
        queue.append({'rank': len(queue)+1, 'scene': row[0], 'category': category,
                      'video_path': f'{row[1]}/{row[0]}/video.mp4'})
record = {'created_utc': datetime.now(timezone.utc).isoformat(),
          'catalogue_sha256': hashlib.sha256(catalogue.read_bytes()).hexdigest(),
          'video_repo': 'DL3DV/DL3DV-ALL-video', 'video_revision': '7c8efaed9584be7326a2acb1a3bc274501aa8657',
          'selection': 'Two bounded unseen catalogue IDs per category in catalogue order, interleaved in listed category order. Existing JSON receipts and Stage 5 queues supply exclusions; check physical venue independence separately.',
          'screen': 'In queue order, identify two distinct static fixtures, each with two targeted and two distinct scoring views, exact native-crop OCR, and stable surrounding landmarks in footage outside the complete close pass. Only then fit a map and check tracks, localization, context, view separation and venue independence.',
          'role_precedence': 'Preserve qualified original rank 6; first two qualified independent rooms for development, third for confirmation. Seal choices and rules before scores.',
          'candidate_limit': len(queue), 'queue': queue}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
print(out, hashlib.sha256(out.read_bytes()).hexdigest())
