"""Qualify a revised development line with frozen Stage 2 registrations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from register_split_or_rescan_stage2 import (
    OUTPUT as ORIGINAL, SIZE, STAGE1, camera, on_plane, plane_warp, project,
    read, sha, stats, transform, write,
)
from score_split_or_rescan_stage2 import (
    MIN_SUPPORT, UPRIGHT, centered_crop, cer, dose_for_ratio, fidelity,
    load_image, ocr, perturb,
)


OUTPUT = ORIGINAL.with_name("stage2_line_revision_20261130")
# Subdivide the first line's 0.25–0.3125 fidelity transition. The pass
# criteria stay fixed and the width is calibrated from image evidence alone.
DOSES = (.025, .0625, .125, .1875, .25, .25390625, .2578125, .265625, .28125,
         .3125, .375, .5)
AXES = ("tx", "ty", "tz", "rx", "ry", "rz")
# Integer coordinates in the common rectification at native scale. Candidate
# answers were transcribed visually before running OCR or pose perturbations.
CANDIDATES = (
    ("collection", "collection of dry facts to", (33, 183, 334, 209), 193, (51, 65, 74, 113, 315)),
    ("depths", "into the hidden depths of its", (34, 129, 382, 155), 135, (48, 109, 145, 160, 191, 242, 337)),
    ("bridge", "comes a bridge leading you", (34, 102, 378, 129), 108, (151, 175, 191, 233, 276, 282)),
    ("artifacts", "Here, artifacts no longer", (35, 47, 338, 74), 56, (49, 61, 141, 191, 254)),
    ("past", "to feel the past come alive", (31, 266, 359, 291), 272, (77, 111, 133, 310, 317)),
)
CRITERION = {"psnr_db_min": 20., "one_pixel_edge_f1_min": .80, "exact_recognition_required": True}
REFERENCE = 3376


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_frozen_inputs():
    stage1 = read(STAGE1 / "verification.json")
    for filename, checksum in stage1["payload_sha256"].items():
        if sha(STAGE1 / filename) != checksum:
            raise ValueError(f"Frozen Stage 1 data changed: {filename}")
    stage2 = read(ORIGINAL / "verification.json")
    paths = [ORIGINAL / "registration.json", STAGE1 / "verification.json"]
    for path in paths:
        if sha(path) != stage2["payload_sha256"][path.as_posix()]:
            raise ValueError(f"Frozen Stage 2 data changed: {path}")
    records = [json.loads(line) for line in (STAGE1 / "capture_manifest.jsonl")
               .read_text(encoding="utf-8").splitlines()]
    records = {row["frame_id"]: row for row in records if row["capture_id"] == "710d9d02a3"}
    registrations = [row for row in read(ORIGINAL / "registration.json") if row["frame_id"] in records
                     and not row["role"].startswith("initial_")]
    for row in registrations:
        for key in ("board", "global"):
            path = ORIGINAL / "points" / f'{row["label"]}_{key}.npz'
            if sha(path) != stage2["payload_sha256"][path.as_posix()]:
                raise ValueError(f"Frozen Stage 2 correspondences changed: {path}")
    original = next(row for row in read(STAGE1 / "development/references.json")["records"]
                    if row["frame_id"] == REFERENCE)
    board = read(STAGE1 / "initial_inputs.json")["board"]
    selected = next(row for row in registrations if row["frame_id"] == REFERENCE)
    offset = np.array([[1., 0., 42.], [0., 1., 155.], [0., 0., 1.]])
    native_to_panel = offset @ np.array(original["native_to_upright_then_crop_homography"]) @ UPRIGHT
    return (records, registrations, selected, native_to_panel,
            np.array(board["plane_corners_world_m"]), np.array(board["front_normal_world"]))


def line_samples(crop, crop_h, coordinates, row):
    _, binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    ink = binary[row] == 0
    spans = np.flatnonzero(np.diff(np.r_[False, ink, False]))
    samples = []
    for x in coordinates:
        match = [(start, stop) for start, stop in zip(spans[::2], spans[1::2])
                 if start - 1 <= x <= stop]
        if len(match) != 1:
            continue
        start, stop = match[0]
        if not 2 <= stop - start <= 8:
            continue
        ends = transform([[start - .5, row], [stop - .5, row]], np.linalg.inv(crop_h))
        samples.append({"endpoints_native_px": ends.tolist(),
                        "width_native_px": float(np.linalg.norm(ends[1] - ends[0]))})
    return samples


def candidate_reference(spec, image, native_to_panel):
    label, answer, (x0, y0, x1, y1), scan_y, scan_x = spec
    transform_crop = np.array([[1., 0., -x0], [0., 1., -y0], [0., 0., 1.]]) @ native_to_panel
    dims = (x1 - x0, y1 - y0)
    crop = centered_crop(image, transform_crop, dims)
    points = transform([[0., 0.], [dims[0] - 1., 0.], [dims[0] - 1., dims[1] - 1.], [0., dims[1] - 1.]],
                       np.linalg.inv(transform_crop))
    samples = line_samples(crop, transform_crop, [x - x0 for x in scan_x], scan_y - y0)
    return {"candidate": label, "answer": answer, "crop_homography_native": transform_crop.tolist(),
            "dimensions_px": list(dims), "polygon_native_px": points.tolist(), "stroke_samples": samples,
            "source_ocr": ocr(crop)}, crop


def tolerant_edge_f1(a, b):
    def edge(img):
        return cv2.Canny(img, 50, 120) > 0
    a_edge, b_edge = edge(a), edge(b)
    disk = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    precision = float((a_edge & (cv2.dilate(b_edge.astype(np.uint8), disk) > 0)).sum() / max(1, a_edge.sum()))
    recall = float((b_edge & (cv2.dilate(a_edge.astype(np.uint8), disk) > 0)).sum() / max(1, b_edge.sum()))
    return 2 * precision * recall / max(1e-8, precision + recall)


def matched_metrics(candidate, crops, ratio):
    rows = []
    label, answer, base = candidate
    for axis, sign, kind, crop in crops:
        text = ocr(crop)
        rows.append({"candidate": label, "stroke_ratio": ratio, "axis": axis, "sign": sign,
                     "condition": kind, "ocr": text, "exact": text == answer,
                     "cer": cer(text, answer), **fidelity(crop, base),
                     "one_pixel_edge_f1": tolerant_edge_f1(crop, base)})
    return rows


def pose_sweep(ref, image, baseline, pose, k, corners, normal, workers):
    h = np.array(ref["crop_homography_native"])
    size = tuple(ref["dimensions_px"])
    x, y = np.meshgrid(np.linspace(0, size[0] - 1, 9), np.linspace(0, size[1] - 1, 5))
    uv = transform(np.column_stack((x.ravel(), y.ravel())), np.linalg.inv(h))
    world = on_plane(uv, pose, k, corners[0], normal)
    reference_uv = project(world, pose, k)[0]
    width = ref["stroke_width_px"]
    jobs = []
    for ratio in DOSES:
        crops = []
        for dof, axis in enumerate(AXES):
            pair = []
            for sign in (-1, 1):
                dose = dose_for_ratio(world, reference_uv, pose, k, width, dof, sign, ratio)
                other = perturb(pose, dof, sign * dose)
                warped = centered_crop(image, h @ plane_warp(corners, pose, k, other, k), size)
                pair.append(warped)
                crops.append((axis, sign, "single", warped))
            crops.append((axis, 0, "opposing", cv2.addWeighted(pair[0], .5, pair[1], .5, 0.)))
        jobs.append(workers.submit(matched_metrics, (ref["candidate"], ref["answer"], baseline), crops, ratio))
    rows = [row for future in jobs for row in future.result()]
    levels = []
    tolerance = None
    contiguous = True
    for ratio in DOSES:
        subset = [row for row in rows if row["stroke_ratio"] == ratio]
        exact = sum(row["exact"] for row in subset)
        psnr = min(row["psnr_db"] for row in subset)
        edge = min(row["one_pixel_edge_f1"] for row in subset)
        passed = (exact == len(subset) and psnr >= CRITERION["psnr_db_min"]
                  and edge >= CRITERION["one_pixel_edge_f1_min"])
        contiguous &= passed
        if contiguous:
            tolerance = ratio
        levels.append({"ratio": ratio, "cases": len(subset), "exact_count": exact,
                       "minimum_psnr_db": psnr, "minimum_one_pixel_edge_f1": edge,
                       "minimum_exact_pixel_edge_f1": min(row["edge_f1"] for row in subset),
                       "passed": passed})
    return rows, levels, tolerance


def raw_path(meta, kind):
    return ORIGINAL / "points" / f'{meta["label"]}_{kind}.npz'


def pad_gap(points, polygon):
    polygon = np.float32(polygon)
    return -max(cv2.pointPolygonTest(polygon, tuple(point), True) for point in points)


def inspect_reference_gap(selected, polygon):
    with np.load(raw_path(selected, "board")) as board, np.load(raw_path(selected, "global")) as global_fit:
        points = np.vstack((board["observed_fit"][board["fit_retained"]],
                            global_fit["observed"][global_fit["inlier"]]))
    return float(pad_gap(points, polygon))


def examine_cameras(reference, records, registrations, selected, corners, normal, out):
    pose_ref = np.array(selected["local_world_to_camera"])
    k_ref = camera(records[REFERENCE])
    strokes = np.array([item["endpoints_native_px"] for item in reference["stroke_samples"]])
    stroke_world = on_plane(strokes.reshape(-1, 2), pose_ref, k_ref, corners[0], normal)
    crop_h = np.array(reference["crop_homography_native"])
    polygon = np.asarray(reference["polygon_native_px"])
    width, height = reference["dimensions_px"]
    near_box = np.array([[-9, -12], [width + 8, -12], [width + 8, height + 11], [-9, height + 11]])
    reference_near = transform(near_box, np.linalg.inv(crop_h))
    tolerance = reference["median_ratio_limit"]
    rows, cameras = [], {}
    for meta in registrations:
        frame = meta["frame_id"]
        record = records[frame]
        pose = np.array(meta["local_world_to_camera"])
        k = camera(record)
        predicted_stroke, z = project(stroke_world, pose, k)
        widths = np.linalg.norm(np.diff(predicted_stroke.reshape(-1, 2, 2), axis=1)[:, 0], axis=1)
        median_width = float(np.median(widths))
        bound = median_width if frame == REFERENCE else float(widths.min())
        map_h = plane_warp(corners, pose_ref, k_ref, pose, k)
        crop_in_view = transform(polygon, map_h)
        near_in_view = transform(reference_near, map_h)
        with np.load(raw_path(meta, "board")) as points:
            kept = points["check_retained"]
            observed = points["observed_check"][kept]
            predicted = points["predicted"][kept]
            local = np.array([cv2.pointPolygonTest(np.float32(near_in_view), tuple(point), False) >= 0
                              for point in observed], dtype=bool)
            delta = predicted - observed
            spread = np.ptp(points["fractions"][kept], axis=0).tolist()
        panel_stats = stats(delta)
        near_stats = stats(delta[local])
        reasons = []
        if len(observed) < MIN_SUPPORT["withheld_panel"] or min(spread) < MIN_SUPPORT["panel_span_per_axis"]:
            reasons.append("panel_support")
        if local.sum() < MIN_SUPPORT["withheld_near_line"]:
            reasons.append("line_support")
        if (meta["global"]["pnp_inliers"] < MIN_SUPPORT["global_inliers"]
                or meta["global"]["pnp_positive_depth_fraction"] < 1.):
            reasons.append("global_support")
        if ((z <= 0).any() or (predicted_stroke < 0).any() or (predicted_stroke >= SIZE).any() or bound <= 0):
            reasons.append("stroke_projection")
        validity = None
        if "valid_mask" in record:
            mask_info = record["valid_mask"]
            mask_path = Path(mask_info["path"])
            if sha(mask_path) != mask_info["sha256"]:
                raise ValueError(f"Frozen supplemental mask changed: {mask_path}")
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            region = np.zeros_like(mask)
            cv2.fillConvexPoly(region, np.int32(np.rint(crop_in_view)), 1)
            validity = float((mask[region > 0] > 0).mean())
            if validity < .90:
                reasons.append("line_mask_coverage_below_90_percent")
        if tolerance is None:
            reasons.append("development_tolerance_unavailable")
        for name, summary in (("panel", panel_stats), ("line", near_stats)):
            if summary is None or tolerance is None:
                continue
            if summary["median"] / bound > tolerance:
                reasons.append(f"{name}_median")
            if summary["p90"] / bound > 2 * tolerance:
                reasons.append(f"{name}_p90")
            if max(map(abs, summary["signed_xy"])) / bound > tolerance:
                reasons.append(f"{name}_signed_bias")
        rows.append({"frame": frame, "role": meta["role"], "global_inliers": meta["global"]["pnp_inliers"],
                     "panel": panel_stats, "near_line": near_stats, "panel_span": spread,
                     "median_stroke_px": median_width, "acceptance_stroke_px": bound,
                     "near_line_median_ratio": None if near_stats is None else near_stats["median"] / bound,
                     "near_line_p90_ratio": None if near_stats is None else near_stats["p90"] / bound,
                     "line_crop_native": crop_in_view.tolist(), "line_valid_mask_fraction": validity,
                     "qualified": not reasons, "reasons": reasons})
        img = cv2.imread(record["image_path"], cv2.IMREAD_COLOR)
        cv2.polylines(img, [np.int32(np.rint(crop_in_view))], True, (0, 255, 255), 2)
        for pt, pred in zip(observed[local], predicted[local]):
            a, b = (tuple(np.int32(np.rint(p))) for p in (pt, pred))
            cv2.line(img, a, b, (20, 20, 255), 1)
            cv2.circle(img, a, 2, (60, 255, 80), 1)
        upright = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        assert cv2.imwrite(str(out / "overlays" / f"{frame:06}.jpg"), upright)
        if not reasons:
            k_raster = k.copy()
            k_raster[:2, 2] += .5
            packet = {"frame_id": frame, "role": meta["role"], "image_path": record["image_path"],
                      "image_file_sha256": record["image_file_sha256"], "image_size": list(SIZE),
                      "world_to_camera": np.vstack((pose, [0., 0., 0., 1.])).tolist(),
                      "opencv_K": k.tolist(), "gsplat_K_native": k_raster.tolist(),
                      "distortion_coefficients": None}
            if frame == REFERENCE:
                packet.update(crop_homography_native=reference["crop_homography_native"],
                              crop_dimensions_px=reference["dimensions_px"],
                              score_mask=reference["score_mask"], score_mask_sha256=reference["score_mask_sha256"])
            else:
                packet.update(valid_mask=record["valid_mask"], assigned_arms=record["assigned_arms"])
            cameras[frame] = packet
    return rows, cameras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(exist_ok=True)
    cv2.setNumThreads(3)
    records, registrations, selected, native_to_panel, corners, normal = load_frozen_inputs()
    image = load_image(records[REFERENCE])
    k = camera(records[REFERENCE])
    pose = np.array(selected["local_world_to_camera"])
    manifest, perturbations = [], []
    with ThreadPoolExecutor(max_workers=5) as workers:
        for spec in CANDIDATES:
            ref, crop = candidate_reference(spec, image, native_to_panel)
            ref["pose_fit_center_gap_px"] = inspect_reference_gap(selected, ref["polygon_native_px"])
            ref["stroke_width_px"] = (float(np.median([item["width_native_px"] for item in ref["stroke_samples"]]))
                                      if ref["stroke_samples"] else None)
            assert cv2.imwrite(str(out / f'candidate_{ref["candidate"]}.png'), crop)
            reasons = []
            if ref["source_ocr"] != ref["answer"]:
                reasons.append("source_ocr")
            if len(ref["stroke_samples"]) < 3:
                reasons.append("stroke_samples")
            if ref["pose_fit_center_gap_px"] < 18.:
                reasons.append("pose_fit_exclusion")
            ref["reasons"] = reasons
            ref["median_ratio_limit"] = None
            if not reasons:
                rows, ref["levels"], ref["median_ratio_limit"] = pose_sweep(
                    ref, image, crop, pose, k, corners, normal, workers)
                perturbations.extend(rows)
            manifest.append(ref)
            print(ref["candidate"], ref["source_ocr"], ref["pose_fit_center_gap_px"], ref["stroke_width_px"],
                  ref["reasons"], ref["median_ratio_limit"], flush=True)
    write(out / "line_selection.json", {"frame": REFERENCE, "criterion": CRITERION, "doses": list(DOSES),
                                        "selection": "Largest contiguous passing tolerance, listed candidate order breaks ties.",
                                        "candidates": manifest})
    if perturbations:
        write_csv(out / "pose_sensitivity.csv", perturbations)
    positive = [ref for ref in manifest if ref["median_ratio_limit"] is not None]
    result = {"stage3_booth_gate": "BLOCKED", "targeted": [], "extra_wide": [],
              "scoring_camera": None, "matched_qualified_count_per_group": 0,
              "required_count_per_group": MIN_SUPPORT["minimum_usable_photos_per_group"]}
    if positive:
        reference = max(positive, key=lambda ref: ref["median_ratio_limit"])
        mask = np.zeros(SIZE[::-1], np.uint8)
        cv2.fillConvexPoly(mask, np.int32(np.rint(reference["polygon_native_px"])), 255)
        score_path = out / "score_mask.png"
        assert cv2.imwrite(str(score_path), mask)
        reference.update(score_mask=score_path.as_posix(), score_mask_sha256=sha(score_path),
                         source_frame=REFERENCE, source_image_file_sha256=records[REFERENCE]["image_file_sha256"],
                         p90_ratio_limit=2 * reference["median_ratio_limit"])
        write(out / "selected_reference.json", reference)
        checks, cameras = examine_cameras(reference, records, registrations, selected, corners, normal, out)
        write(out / "pose_qualification.json", checks)
        groups = read(STAGE1 / "protocol.json")["roles"]["supplemental"]["candidate_order"]
        targeted = [cameras[frame] for frame in groups["targeted"] if frame in cameras]
        wide = [cameras[frame] for frame in groups["extra_wide"] if frame in cameras]
        count = min(len(targeted), len(wide))
        result.update(targeted=targeted[:count], extra_wide=wide[:count],
                      unmatched_qualified=targeted[count:] + wide[count:],
                      scoring_camera=cameras.get(REFERENCE), matched_qualified_count_per_group=count)
        if count >= result["required_count_per_group"] and result["scoring_camera"] is not None:
            result["stage3_booth_gate"] = "PASS"
    write(out / "qualified_cameras.json", result)
    print(result["stage3_booth_gate"], result["matched_qualified_count_per_group"], flush=True)


if __name__ == "__main__":
    main()
