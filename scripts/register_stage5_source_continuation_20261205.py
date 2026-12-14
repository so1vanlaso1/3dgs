"""Register one unseen follow-on candidate without changing the original queue."""
import hashlib
import json
import re
import runpy
from datetime import datetime, timezone
from pathlib import Path

base = Path('results/split_or_rescan')
original = base / 'stage5_source_first_intake_20261205/registration.json'
target = base / 'stage5_source_continuation_20261205/registration.json'
if target.exists():
    raise SystemExit('Continuation already registered; do not overwrite.')
catalogue = base / 'stage5_two_scale_fresh_intake_20261204/catalogue.html'
rows = runpy.run_path(str(catalogue.parent / 'venue_catalogue_20261205.py'))['rows']
seen = set()
for path in list(base.rglob('*.json')) + list(Path('docs').glob('STAGE5*.json')):
    try:
        seen.update(re.findall(r'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])', path.read_text(encoding='utf-8')))
    except (UnicodeError, OSError):
        pass
row = next(r for r in rows if r[2] == 'bd' and r[6] == 'Bookstores' and r[0] not in seen)
prior = json.loads(original.read_text(encoding='utf-8'))
record = {'created_utc': datetime.now(timezone.utc).isoformat(),
          'continuation_of_sha256': hashlib.sha256(original.read_bytes()).hexdigest(),
          'catalogue_sha256': hashlib.sha256(catalogue.read_bytes()).hexdigest(),
          'video_repo': prior['video_repo'], 'video_revision': prior['video_revision'],
          'selection': 'One next unseen Bookstores catalogue ID in catalogue order, resuming the registered category cycle after Art-Galleries. Existing JSON receipts and Stage 5 queues supply exclusions; check physical venue independence separately. Screen only if original rank 12 fails.',
          'screen': prior['screen'], 'role_precedence': prior['role_precedence'],
          'candidate_limit': 1, 'queue': [{'rank': 1, 'scene': row[0], 'category': row[6], 'video_path': f'{row[1]}/{row[0]}/video.mp4'}]}
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
print(target, hashlib.sha256(target.read_bytes()).hexdigest(), row[0])
