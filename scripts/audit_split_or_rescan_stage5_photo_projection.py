"""Check two-photo detail transfer on the released clothing and bedding signs."""

import cv2
import numpy as np

import audit_split_or_rescan_stage5_clothing_strokes as audit


def run(rank, registration):
    source, matrix, _ = audit.panel.room(rank, registration)
    scene = audit.trial.shared.confirmation.ConfirmationScene(source, audit.OUT / matrix.parent.name)
    audit.require(audit.read(scene.out / 'protocol.json') == audit.read(matrix / 'protocol.json'),
                  'Released protocol mismatch')
    scene.pixel_center_k = scene.k.copy()
    scene.pixel_center_k[:2, 2] -= .5
    word = scene.words[0]
    images = {}
    for frame in scene.roles[word]['targeted'] + scene.roles[word]['score']:
        images[frame] = cv2.cvtColor(scene.rgb(frame), cv2.COLOR_RGB2GRAY)
        control = scene.rectify(images[frame], word, frame)
        audit.require(audit.replay.transcript(control, False) == word, 'Native source OCR mismatch')

    rows = []
    for src in scene.roles[word]['targeted']:
        x, y, w, h = cv2.boundingRect(np.float32(scene.records[word][src]['quad']))
        support = np.zeros_like(images[src])
        support[max(0, y-18):y+h+18, max(0, x-18):x+w+18] = 255
        for dst in scene.roles[word]['score']:
            mapping = cv2.getPerspectiveTransform(np.float32(scene.quad(word, src)),
                                                  np.float32(scene.quad(word, dst)))
            projected = cv2.warpPerspective(images[src], mapping, scene.size)
            covered = cv2.warpPerspective(support, mapping, scene.size)
            coverage = float(np.mean(scene.rectify(covered, word, dst) == 255))
            audit.require(coverage == 1., 'Score crop extends outside the supplemental viewport')
            crop = scene.rectify(projected, word, dst)
            ocr = audit.replay.transcript(crop, False)
            rows.append(dict(room=scene.name, word=word, source=src, destination=dst,
                             coverage=coverage, ocr=ocr, exact=int(ocr == word)))
    return rows


if __name__ == '__main__':
    registration = audit.read(audit.panel.REGISTRATION)
    rows = run(19, registration) + run(30, registration)
    audit.replay.csv_rows(audit.OUT / 'source_plane_transfer.csv', rows)
    for row in rows:
        print(row)
