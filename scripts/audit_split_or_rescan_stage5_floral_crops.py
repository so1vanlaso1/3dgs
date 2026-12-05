"""Audit the released floral score crops without changing official scores."""

from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

from run_split_or_rescan_stage5_floral import OUT, freeze, replay, sha


MATRIX = OUT / 'matrix'
AUDIT = OUT / 'followup' / 'crop_audit'
CASES = {'MEATS': ('AA', 'BA', 'DA', 'EA'), 'OLIVER': ('AA', 'AB', 'CA', 'AD', 'AE')}


def crop(path):
    data = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if data is None:
        raise FileNotFoundError(path)
    return data


def replay_ocr(row):
    path, expected, ref = row
    data = crop(path)
    raw = replay.transcript(data, False)
    if raw != expected:
        raise ValueError(f'{path}: OCR {raw!r} != {expected!r}')
    h, w = data.shape
    dx, dy = round(.05 * w), round(.05 * h)
    variants = {'invert': 255 - data, 'inset_5pct': data[dy:-dy, dx:-dx]}
    result = {'path': str(path), 'sha256': sha(path), 'ocr': raw,
              'variant_ocr': {k: replay.transcript(arr, False) for k, arr in variants.items()}}
    if ref is not None:
        def edge(img):
            fl = img.astype(np.float32)
            return fl - cv2.GaussianBlur(fl, (0, 0), 2)

        src, pred = edge(crop(ref)), edge(data)
        if src.shape != pred.shape:
            raise ValueError(f'Score crop shape mismatch: {path}')
        dx, dy = round(.12 * w), round(.12 * h)
        center = pred[dy:-dy, dx:-dx]
        scores = cv2.matchTemplate(src, center, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv2.minMaxLoc(scores)
        result.update(highpass_rms_ratio=float(center.std() / src[dy:-dy, dx:-dx].std()),
                      highpass_correlation=float(scores[dy, dx]),
                      best_translation_correlation=best, best_translation_px=[x-dx, y-dy])
    return result


def contact(word, frame, ref):
    def tile(path, label):
        data = cv2.resize(crop(path), (235, 83), interpolation=cv2.INTER_NEAREST)
        bar = np.full((24, 235), 255, np.uint8)
        cv2.putText(bar, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .46, 0, 1, cv2.LINE_AA)
        return np.vstack([bar, data])

    lines = []
    for seed in (43, 71, 101):
        tiles = [tile(ref, f'{word} source {frame}')]
        for case in CASES[word]:
            tiles.append(tile(MATRIX / f'seed{seed}' / case / f'{word}_{int(frame):05d}.png',
                              f'{seed} {case}'))
        lines.append(np.hstack(tiles))
    if not cv2.imwrite(str(AUDIT / f'{word}_{frame}.png'), np.vstack(lines)):
        raise OSError(f'Failed to save {word}/{frame}')


def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    rows = replay.read_csv(MATRIX / 'text_scores.csv')
    refs = {(r['target'], r['frame']): OUT / 'source_map_v2' / f"{r['target'].lower()}_{int(r['frame']):05d}_source.png"
            for r in rows}
    jobs = [(path, word, None) for (word, _), path in refs.items()]
    for row in rows:
        ref = refs[row['target'], row['frame']]
        path = MATRIX / f"seed{row['seed']}" / row['case'] / f"{row['target']}_{int(row['frame']):05d}.png"
        jobs.append((path, row['ocr'], ref))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(replay_ocr, jobs))
    freeze(AUDIT / 'ocr_and_alignment.json', {'archived_text_sha256': sha(MATRIX / 'text_scores.csv'),
            'source': results[:len(refs)], 'renders': [dict(row, **record) for row, record in
            zip(rows, results[len(refs):])], 'official_scores_changed': False})
    for (word, frame), ref in refs.items():
        contact(word, frame, ref)
    print(f'Reproduced {len(refs)} source and {len(rows)} reconstruction OCR strings', flush=True)


if __name__ == '__main__':
    main()
