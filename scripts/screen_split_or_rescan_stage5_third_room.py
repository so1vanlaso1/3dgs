"""Qualify printed targets in the independent prehistoric gallery archive."""

from pathlib import Path

import cv2
import numpy as np
import unicodedata
from argparse import ArgumentParser

from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_stage2 import centered_crop, ocr


DATA = Path('data/room_improve_sdk_rectified_20261103')
OUT = Path('results/split_or_rescan/stage5_third_room_screen_20261201')
CALIBRATION = DATA / 'rgbd/calibration.json'
TARGETS = {
    'world_map': (15, [[412,177],[456,177],[456,193],[412,193]], (183, 68, 503, 305), 'AFRICA',
                  list(range(4, 23)) + list(range(120, 138)) + list(range(397, 409))),
    'vietnam_map': (399, [[622,101],[667,93],[667,107],[622,115]], (540, 60, 685, 357), 'VIET NAM',
                    list(range(0, 14)) + list(range(109, 130)) + list(range(391, 413))),
}
COUNTER = Path('data/counter_factor2')
COUNTER_IMAGES = sorted((COUNTER / 'images').glob('*.JPG'))
COUNTER_TARGETS = {
    'carton': (140, np.multiply([[193,218],[252,220],[252,234],[193,232]], 1558/1200).tolist(),
               tuple(round(v*1558/1200) for v in (148,206,284,245)), '12 BRITISH', range(81,154)),
    'jar': (55, np.multiply([[536,685],[562,679],[562,690],[536,701]], 1558/1200).tolist(),
            tuple(round(v*1558/1200) for v in (492,663,580,740)), 'COCO', range(48,110)),
}


def source(frame):
    return DATA / 'images' / f'frame_{frame:06}.png'


def rect(box):
    x0, y0, x1, y1 = box
    return np.float32([[x0,y0], [x1,y0], [x1,y1], [x0,y1]])


def transcript(patch, bright=True):
    answer = ocr(255-patch if bright else patch).upper()
    return ''.join(letter for letter in unicodedata.normalize('NFKD', answer)
                   if not unicodedata.combining(letter))


def screen(out, targets, source_image, bright):
    out.mkdir(parents=True, exist_ok=True)
    sift = cv2.SIFT_create(nfeatures=4500, contrastThreshold=.015)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    ledger = out / 'screen.json'
    best = read(ledger) if ledger.exists() else {}
    for name, (anchor, crop, context, answer, frames) in targets.items():
        base = cv2.imread(str(source_image(anchor)), cv2.IMREAD_GRAYSCALE)
        shape = base.shape[::-1]
        mask = np.zeros_like(base)
        cv2.fillConvexPoly(mask, rect(context).astype('i'), 255)
        a_key, a_desc = sift.detectAndCompute(base, mask)
        size = (225, 72)
        dest = rect((0, 0, size[0]-1, size[1]-1))
        scores = []
        for frame in frames:
            path = source_image(frame)
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            b_key, b_desc = sift.detectAndCompute(gray, None)
            pairs = matcher.knnMatch(a_desc, b_desc, k=2)
            good = [a for a, b in pairs if a.distance < .75*b.distance]
            if len(good) < 10:
                continue
            a = np.float32([a_key[m.queryIdx].pt for m in good])
            b = np.float32([b_key[m.trainIdx].pt for m in good])
            h, inliers = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 1.25)
            if h is None or inliers.sum() < 10:
                continue
            keep = inliers.ravel().astype(bool)
            error = np.linalg.norm(cv2.perspectiveTransform(a[None], h)[0]-b, axis=1)[keep]
            corners = cv2.perspectiveTransform(np.float32(crop)[None], h)[0]
            if not (np.isfinite(corners).all() and (corners >= 3).all() and (corners < np.asarray(shape)-3).all()
                    and cv2.isContourConvex(corners) and cv2.contourArea(corners, oriented=True) > 20):
                continue
            width = float(np.mean(np.linalg.norm(corners[[1,2]]-corners[[0,3]], axis=1)))
            anchor_width = np.linalg.norm(np.subtract(crop[1], crop[0]))
            if not .22*anchor_width < width < 3*anchor_width:
                continue
            transform = cv2.getPerspectiveTransform(corners, dest)
            patch = centered_crop(gray, transform, size)
            final_size = (197, 57) if name == 'jar' else size
            if final_size != size:
                patch = patch[:final_size[1], :final_size[0]]
                rectified_corners = rect((0, 0, final_size[0]-1, final_size[1]-1))
                corners = cv2.perspectiveTransform(rectified_corners[None], np.linalg.inv(transform))[0]
                width = float(np.mean(np.linalg.norm(corners[[1,2]]-corners[[0,3]], axis=1)))
            cv2.imwrite(str(out / f'{name}_{frame:03}.png'), patch)
            raw = transcript(patch, bright or name == 'jar')
            scores.append({'frame': frame, 'anchor': anchor, 'answer': answer, 'ocr': raw,
                           'exact': int(raw.upper() == answer), 'width_px': width,
                           'matches': len(good), 'inliers': int(keep.sum()), 'p90_px': float(np.percentile(error,90)),
                           'image_sha256': sha(path), 'quad': corners.tolist(), 'crop_h': transform.tolist(),
                           'crop_size': list(final_size)})
            print(name, frame, round(width, 1), int(keep.sum()), raw, flush=True)
        best[name] = scores
        csv_rows(out / f'{name}.csv', [{k:v for k,v in r.items() if k not in ('quad','crop_h','crop_size')} for r in scores])
    write(ledger, best)


if __name__ == '__main__':
    cv2.setNumThreads(2)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--counter', action='store_true')
    parser.add_argument('--target', choices=list(COUNTER_TARGETS))
    args = parser.parse_args()
    if args.counter:
        targets = ({args.target: COUNTER_TARGETS[args.target]} if args.target else COUNTER_TARGETS)
        screen(OUT / 'counter', targets, COUNTER_IMAGES.__getitem__, bright=False)
    else:
        screen(OUT, TARGETS, source, bright=True)
