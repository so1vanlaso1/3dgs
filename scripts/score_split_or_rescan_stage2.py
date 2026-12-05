"""Measure pose sensitivity and qualify the Stage 2 development cameras."""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from skimage.metrics import structural_similarity

from register_split_or_rescan_stage2 import (
    ANCHOR, DEVELOPMENT, OUTPUT, SIZE, SOURCE, STAGE1, NativeFrames, camera, on_plane, plane_warp,
    pose_vector, project, read, resize_pixels, rgb_depth, sha, stats, view, write,
)


matplotlib.use("Agg")
import matplotlib.pyplot as plt


TRIAGE_LEVELS = [.025, .05, .0625, .10, .125, .25, .5, 1., 1.5, 2., 3.]
MIN_SUPPORT = {"global_inliers": 12, "withheld_panel": 12,
               "withheld_near_line": 6, "panel_span_per_axis": .35,
               "minimum_usable_photos_per_group": 2}
FIDELITY = {"psnr_db": 20., "edge_f1": .80}
UPRIGHT = np.array([[0., -1., SIZE[1] - 1], [1., 0., 0.], [0., 0., 1.]])


def load_image(record):
    path = Path(record["image_path"])
    assert sha(path) == record["image_file_sha256"]
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert image.shape == SIZE[::-1]
    return image


def centered_crop(image, homography, size):
    return cv2.warpPerspective(image, homography, size, flags=cv2.INTER_LINEAR)


def ocr(crop):
    _, binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    binary = cv2.resize(binary, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    binary = cv2.copyMakeBorder(binary, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    ok, buf = cv2.imencode(".png", binary)
    assert ok
    process = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "7", "-l", "eng"],
                             input=buf.tobytes(), check=True, capture_output=True)
    return process.stdout.decode("utf-8").strip()


def cer(prediction, answer):
    prev = list(range(len(answer) + 1))
    for i, a in enumerate(prediction, start=1):
        row = [i]
        for j, b in enumerate(answer, start=1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (a != b)))
        prev = row
    return prev[-1] / len(answer)


def fidelity(observed, baseline):
    mse = float(np.mean((observed.astype(float) - baseline) ** 2))
    a = cv2.Canny(observed, 50, 120) > 0
    b = cv2.Canny(baseline, 50, 120) > 0
    # Exact edge overlap at the fixed crop pixels. Record SSIM separately.
    f1 = float(2 * np.sum(a & b) / max(1, a.sum() + b.sum()))
    return {"psnr_db": 99. if mse == 0 else float(20 * np.log10(255 / np.sqrt(mse))),
            "ssim": float(structural_similarity(baseline, observed, data_range=255)),
            "edge_f1": f1}


def perturb(pose, dof, step):
    delta = np.zeros(3)
    delta[dof % 3] = step
    if dof < 3:
        return np.column_stack((pose[:, :3], pose[:, 3] - delta))
    # Rotate about the optical center, with axes in the estimated camera frame.
    return Rotation.from_rotvec(delta).as_matrix() @ pose


def camera_convention(initial, size):
    anchor = next(row for row in initial["fit_frames"] if row["frame_id"] == ANCHOR)
    pose, k = view(anchor), camera(anchor)
    depth, conf = rgb_depth(SOURCE, ANCHOR)
    mask = np.zeros(depth.shape, np.uint8)
    polygon = np.asarray(initial["board"]["anchor_polygon_native_px"])
    cv2.fillConvexPoly(mask, np.rint(polygon / 7.5).astype(np.int32), 1)
    y, x = np.where((mask > 0) & (conf == 2) & (depth > 0))
    uv = np.column_stack((x, y)) * 7.5
    z = depth[y, x] * .001
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T
    world = (rays * z[:, None] - pose[:, 3]) @ pose[:, :3]
    points, positive = project(world, pose, k)
    half_k = k.copy()
    half_k[:2, 2] += .5
    renderer = project(world, pose, half_k)[0]
    raster_errors = {}
    for scale in (1., .5, .375):
        raster_k = half_k.copy()
        raster_k[:2] *= scale
        uv_raster = project(world, pose, raster_k)[0] - .5
        raster_errors[str(scale)] = float(abs(uv_raster - resize_pixels(uv, scale)).max())
    assert (positive > 0).all() and np.max(abs(points - uv)) < 1e-8
    assert np.max(abs(renderer - .5 - uv)) < 1e-8 and max(raster_errors.values()) < 1e-8
    centers = np.asarray(initial["board"]["plane_corners_world_m"])
    centered = centers - centers[0]
    source_calibrations = {}
    for root in (SOURCE, Path("results/split_or_rescan/archive_revisit_20261130/710d9d02a3")):
        path = root / "camera_matrix.csv"
        source_calibrations[path.parent.name] = {
            "archive_camera_matrix": np.loadtxt(path, delimiter=",").tolist(), "sha256": sha(path)}
    return {"native_size": list(size), "depth_size": list(depth.shape[::-1]),
            "image_orientation": "native landscape decoded; rotate clockwise only for upright OCR crop",
            "query_camera_model": "archived per-frame K, operational pinhole, no supplied distortion coefficients",
            "lens_limitation": "No independent calibration target, lens identity or distortion coefficients in the archives.",
            "query_lens_calibration": source_calibrations,
            "camera_units": "+x right, +y down, +z forward; translations and world points in metres",
            "odometry_pose": "camera-to-capture-world", "exported_pose": "Newscan world-to-camera",
            "depth_unit_check": {"millimetres_per_metre": 1000, "median_raw_mm": float(np.median(depth[y, x])),
                                 "median_metres": float(np.median(z)), "samples": len(z),
                                 "panel_span_metres": np.ptp(centered, axis=0).tolist(),
                                 "recorded_fit_panel_plane_residual_mm": initial["board"]["plane_median_abs_residual_mm"]},
            "pose_roundtrip_max_px": float(abs(points - uv).max()),
            "half_pixel_rule": "Add 0.5 to the OpenCV principal point once, then scale the first two rows for gsplat.",
            "rasterizer_coordinate_check_max_px_by_scale": raster_errors}



def lens_diagnostic(registrations, out):
    # Train one effective radial parameter on both supplemental groups, with
    # the last frame of each group and the scoring camera held out. The same
    # poster holdout points compare both models within each validation image.
    candidates = [row for row in registrations if row["role"].startswith("supplemental_")
                  and row.get("local", {}).get("status") == "candidate"]
    train_excluded = {112, 976}
    validation = [row for row in registrations if (row["frame_id"] in train_excluded
                  or row["role"] == "development_reference")
                  and row.get("local", {}).get("status") == "candidate"]
    train = [row for row in candidates if row["frame_id"] not in train_excluded]

    def data(row):
        with np.load(out / "points" / f'{row["label"]}_board.npz') as raw:
            keep, hold = raw["fit_retained"], raw["check_retained"]
            return (raw["world"][keep], raw["observed_fit"][keep], np.asarray(row["intrinsics_cv_native_px"]),
                    raw["world"][hold], raw["observed_check"][hold])

    def radial(world, k, params, k1):
        distortion = np.array([k1, 0., 0., 0., 0.])
        return cv2.projectPoints(world, params[:3], params[3:], k, distortion)[0][:, 0]

    inputs = [data(row) for row in train]
    if len(train) < 4 or len(validation) < 2:
        return {"status": "insufficient_candidate_frames"}
    start = np.r_[0., *(pose_vector(np.array(row["local_world_to_camera"])) for row in train)]

    def objective(params):
        return np.concatenate([(radial(world, k, params[1 + 6 * i:7 + 6 * i], params[0]) - uv).ravel()
                               for i, (world, uv, k, _, _) in enumerate(inputs)])

    bounds = (np.r_[-.3, np.full(len(start) - 1, -np.inf)],
              np.r_[.3, np.full(len(start) - 1, np.inf)])
    result = least_squares(objective, start, bounds=bounds, loss="soft_l1", f_scale=1.2, max_nfev=100)
    k1 = float(result.x[0])
    checks = []
    for row in validation:
        world, uv, k, other_world, other_uv = data(row)
        start_pose = pose_vector(np.array(row["local_world_to_camera"]))
        metrics = {}
        for name, value in (("pinhole", 0.), ("shared_k1", k1)):
            def reprojection(params):
                return (radial(world, k, params, value) - uv).ravel()
            fitted = least_squares(reprojection, start_pose, loss="soft_l1", f_scale=1.2, max_nfev=100)
            metrics[name] = stats(radial(other_world, k, fitted.x, value) - other_uv)
        checks.append({"frame_id": row["frame_id"], **metrics})
    return {"status": "diagnostic_only", "training_frames": [row["frame_id"] for row in train],
            "k1": k1, "optimization_success": bool(result.success), "validation": checks,
            "limitation": "Effective one-parameter correction inferred from a single physical panel. Pose and distortion are confounded. The archives do not establish a physical lens calibration. The exported camera model remains the archived pinhole."}

def dose_for_ratio(world, reference_uv, pose, k, width, dof, direction, goal):
    left, right = 0., .002 if dof < 3 else .0005
    def displacement(step):
        p, z = project(world, perturb(pose, dof, direction * step), k)
        if (z <= 0).any():
            raise ValueError("Pose perturbation moved the reference behind the camera")
        return float(np.median(np.linalg.norm(p - reference_uv, axis=1)) / width)
    while displacement(right) < goal:
        right *= 2
        if right > .3:
            raise ValueError("Could not bracket pose perturbation")
    for _ in range(24):
        mid = .5 * (left + right)
        if displacement(mid) < goal:
            left = mid
        else:
            right = mid
    return right


def calibrate(image, ref, pose, k, corners, normal, out):
    crop_h = np.array(ref["native_to_upright_then_crop_homography"]) @ UPRIGHT
    dims = tuple(ref["crop_dimensions_px"])
    baseline = centered_crop(image, crop_h, dims)
    answer = ref["exact_printed_answer"]
    reference_ocr = ocr(baseline)
    if reference_ocr != answer:
        raise ValueError(f"Stage 2 crop OCR drifted: {reference_ocr!r}")
    stroke = np.asarray([r["endpoints_native_px"] for r in ref["stroke_width"]["samples"]])
    stroke_world = on_plane(stroke.reshape(-1, 2), pose, k, corners[0], normal).reshape(-1, 2, 3)
    width = ref["stroke_width"]["median_native_px"]
    roi_pixels = np.array(ref["polygon_native_px"])
    region_x, region_y = np.meshgrid(np.linspace(0., 1., 9), np.linspace(0., 1., 5))
    u, v = region_x.ravel(), region_y.ravel()
    top = roi_pixels[0] * (1 - u[:, None]) + roi_pixels[1] * u[:, None]
    bottom = roi_pixels[3] * (1 - u[:, None]) + roi_pixels[2] * u[:, None]
    grid = top * (1 - v[:, None]) + bottom * v[:, None]
    grid_world = on_plane(grid, pose, k, corners[0], normal)
    reference_uv = project(grid_world, pose, k)[0]
    rows = []
    examples = []
    for ratio in TRIAGE_LEVELS:
        for dof, axis in enumerate(("tx", "ty", "tz", "rx", "ry", "rz")):
            shifted = []
            for sign in (-1, 1):
                step = dose_for_ratio(grid_world, reference_uv, pose, k, width, dof, sign, ratio)
                perturbed = perturb(pose, dof, sign * step)
                h = plane_warp(corners, pose, k, perturbed, k)
                crop = centered_crop(image, crop_h @ h, dims)
                moved, _ = project(grid_world, perturbed, k)
                residuals = stats(moved - reference_uv)
                guess = ocr(crop)
                rows.append({"ratio": ratio, "axis": axis, "sign": sign, "condition": "single_pose",
                             "offset": sign * (step * 1000. if dof < 3 else np.degrees(step)),
                             "offset_unit": "mm" if dof < 3 else "degree",
                             "measured_median_ratio": residuals["median"] / width,
                             "measured_p90_ratio": residuals["p90"] / width,
                             "signed_x_px": residuals["signed_xy"][0], "signed_y_px": residuals["signed_xy"][1],
                             **fidelity(crop, baseline), "ocr": guess,
                             "exact": guess == answer, "cer": cer(guess, answer)})
                shifted.append(crop)
            mixture = cv2.addWeighted(shifted[0], .5, shifted[1], .5, 0.)
            guess = ocr(mixture)
            rows.append({"ratio": ratio, "axis": axis, "sign": 0, "condition": "symmetric_texture_mixture",
                         **fidelity(mixture, baseline), "ocr": guess,
                         "exact": guess == answer, "cer": cer(guess, answer)})
            if axis == "ry":
                examples.append((ratio, shifted[1], mixture))
    with (out / "pose_sensitivity.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Freeze at the largest contiguous tested level below one full stroke for
    # which all single-pose cases and opposing-view mixtures retain the line
    # and meet the two declared fidelity marks.
    summaries = []
    threshold = None
    prefix_pass = True
    for ratio in TRIAGE_LEVELS:
        subset = [row for row in rows if row["ratio"] == ratio]
        worst = {"minimum_psnr_db": min(row["psnr_db"] for row in subset),
                 "minimum_edge_f1": min(row["edge_f1"] for row in subset),
                 "maximum_cer": max(row["cer"] for row in subset),
                 "exact_count": sum(row["exact"] for row in subset), "cases": len(subset)}
        passed = (worst["minimum_psnr_db"] >= FIDELITY["psnr_db"]
                  and worst["minimum_edge_f1"] >= FIDELITY["edge_f1"]
                  and worst["exact_count"] == len(subset))
        summaries.append({"median_stroke_ratio": ratio, "passed": passed, **worst})
        prefix_pass &= passed
        if prefix_pass and ratio < 1.:
            threshold = ratio
    figure, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, metric, label in zip(axes.ravel(), ("psnr_db", "ssim", "edge_f1", "cer"),
                                 ("PSNR (dB)", "SSIM", "Exact-pixel edge F1", "Character error rate")):
        for category, wording in (("single_pose", "Single pose"), ("symmetric_texture_mixture", "Opposing errors")):
            series = [np.array([row[metric] for row in rows if row["ratio"] == ratio
                                and row["condition"] == category]) for ratio in TRIAGE_LEVELS]
            ax.plot(TRIAGE_LEVELS, [np.median(values) for values in series], marker="o", label=wording)
            ax.fill_between(TRIAGE_LEVELS, [values.min() for values in series],
                            [values.max() for values in series], alpha=.13)
        if threshold is not None:
            ax.axvline(threshold, color=".45", ls="--", lw=1)
        ax.set(xlabel="Median displacement / stroke width", ylabel=label)
        ax.grid(alpha=.2)
    axes[0, 0].legend(loc="best")
    figure.savefig(out / "pose_sensitivity.png", dpi=160)
    plt.close(figure)
    panels = [("Source 3376", baseline)]
    for ratio, single, mix in examples:
        panels.append((f"{ratio:g} stroke | yaw | single / opposing", np.hstack((single, mix))))
    width_px = 2 * baseline.shape[1]
    montage = np.full((sum(im.shape[0] + 24 for _, im in panels), width_px), 255, np.uint8)
    y = 0
    for label, panel in panels:
        cv2.putText(montage, label, (4, y + 17), cv2.FONT_HERSHEY_SIMPLEX, .45, 0, 1, cv2.LINE_AA)
        montage[y + 23:y + 23 + panel.shape[0], :panel.shape[1]] = panel
        y += panel.shape[0] + 24
    assert cv2.imwrite(str(out / "pose_sensitivity_crops.png"), montage)
    return {"method": "Single-image planar reprojection with known injected camera offsets, and equal RGB mixtures of opposing offsets as a multi-view supervision proxy.",
            "limitations": "Measures a planar image-space proxy on one readable development line. The true reference pose is unknown; this is a controlled offset around an estimated camera. Stage 4 tests true synthetic cameras and learned renders.",
            "source_reference": 3376, "reference_ocr": reference_ocr,
            "tesseract": subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0],
            "ocr_args": "--psm 7 -l eng; Otsu; cubic x3; white border 16 px; strip outer whitespace",
            "stroke_width_source_native_px": width, "criterion": FIDELITY,
            "levels": summaries, "median_ratio_limit": threshold,
            "p90_ratio_limit": None if threshold is None else 2 * threshold,
            "max_abs_signed_xy_ratio": threshold}, stroke_world


def overlay(image, path, raw, width):
    predicted, observed = raw["predicted"], raw["observed_check"]
    held = raw["check_retained"]
    if held.sum() == 0:
        return
    roi = np.vstack((predicted[held], observed[held]))
    lo = np.maximum(0, np.floor(roi.min(axis=0) - 24).astype(int))
    hi = np.minimum(SIZE, np.ceil(roi.max(axis=0) + 25).astype(int))
    native = cv2.cvtColor(image[lo[1]:hi[1], lo[0]:hi[0]], cv2.COLOR_GRAY2BGR)
    for a, b in zip(observed[held], predicted[held]):
        start, end = (tuple(np.rint(p - lo).astype(int)) for p in (a, b))
        cv2.line(native, start, end, (255, 190, 0), 1, cv2.LINE_AA)
        cv2.circle(native, start, 2, (0, 255, 170), 1, cv2.LINE_AA)
        cv2.circle(native, end, 1, (20, 70, 255), -1, cv2.LINE_AA)
    canvas = cv2.rotate(native, cv2.ROTATE_90_CLOCKWISE)
    canvas = cv2.copyMakeBorder(canvas, 23, 0, 0, max(0, 320 - canvas.shape[1]),
                                cv2.BORDER_CONSTANT, value=(12, 12, 12))
    caption = f"Observed (green), projected (red) | stroke {width:.2f}px"
    cv2.putText(canvas, caption, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, .40, (220, 220, 220), 1, cv2.LINE_AA)
    assert cv2.imwrite(str(path), canvas)


def evaluate(out, registrations, initial):
    ledger = [json.loads(line) for line in
              (STAGE1 / "capture_manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    records = {(item["split"], item["frame_id"]): item for item in ledger}
    selected = next(row for row in registrations if row["role"] == "development_reference")
    reference = next(row for row in read(STAGE1 / "development/references.json")["records"]
                     if row["frame_id"] == selected["frame_id"])
    assert sha(Path(reference["crop"])) == reference["crop_sha256"]
    assert sha(Path(reference["score_mask"])) == reference["score_mask_sha256"]
    corners = np.array(initial["board"]["plane_corners_world_m"])
    normal = np.array(initial["board"]["front_normal_world"])
    ref_record = records[(selected["role"], selected["frame_id"])]
    ref_pose = np.array(selected["local_world_to_camera"])
    calibration, stroke_world = calibrate(load_image(ref_record), reference, ref_pose,
                                          camera(ref_record), corners, normal, out)
    write(out / "pose_tolerance.json", {**calibration, "support_gate": MIN_SUPPORT})
    (out / "overlays").mkdir(exist_ok=True)
    images = NativeFrames(STAGE1 / "dataset_audit", SIZE)
    accepted, diagnostics = [], []
    for row in registrations:
        record = records[(row["role"], row["frame_id"])]
        frame = row["frame_id"]
        group = row["role"]
        label = row["label"]
        k = camera(record)
        pose = row["local_world_to_camera"]
        raw_path = out / "points" / f"{label}_board.npz"
        entry = {"frame_id": frame, "label": label, "role": group,
                 "control_only": group.startswith("initial_"),
                 "registration_status": row.get("local", {}).get("status", "global_pnp_failed"),
                 "global_inliers": row["global"].get("pnp_inliers"),
                 "global_inlier_ratio": row["global"].get("pnp_inlier_ratio"),
                 "processing_seconds": row["processing_seconds_with_cache"]}
        failures = []
        if pose is None or not raw_path.exists() or entry["registration_status"] != "candidate":
            failures.append(entry["registration_status"])
        else:
            pose = np.array(pose)
            ends, ends_z = project(stroke_world.reshape(-1, 3), pose, k)
            widths = np.linalg.norm(np.diff(ends.reshape(-1, 2, 2), axis=1)[:, 0], axis=1)
            width = float(np.median(widths))
            bound = width if label == selected["label"] else float(np.min(widths))
            segment_inside = ((ends >= 0) & (ends < np.array(SIZE))).all(axis=1) & (ends_z > 0)
            measurable = bool(segment_inside.all() and bound > 0)
            entry["stroke_width"] = {"median_px": width, "conservative_denominator_px": bound,
                                     "sample_range_px": [float(widths.min()), float(widths.max())],
                                     "endpoints_native_px": ends.tolist(),
                                     "all_endpoints_in_view": measurable,
                                     "method": ("direct Stage 1 Otsu widths" if label == selected["label"]
                                                else "Stage 1 stem segments transferred through the fit-only board plane; minimum projected width gates"),
                                     "limitation": "Projected range spans five stems. Camera and plane biases are not independent width measurements."}
            with np.load(raw_path) as raw:
                image = (cv2.cvtColor(images[frame], cv2.COLOR_RGB2GRAY) if group.startswith("initial_")
                         else load_image(record))
                overlay(image, out / "overlays" / f"{label}.png", raw, width)
            local = row["local"]
            entry.update(local_support=local["check_matches"], near_line_support=local["check_near_line_matches"],
                         support_span=local["check_fraction_span"])
            if row["known_world_to_camera"] is not None:
                known = np.array(row["known_world_to_camera"])
                entry["recovered_vs_odometry"] = {
                    "camera_center_error_mm": float(1000 * np.linalg.norm(
                        -pose[:, 3] @ pose[:, :3] + known[:, 3] @ known[:, :3])),
                    "rotation_error_deg": float(np.degrees(Rotation.from_matrix(
                        pose[:, :3] @ known[:, :3].T).magnitude()))}
            if group != "initial_fit" and (entry["global_inliers"] or 0) < MIN_SUPPORT["global_inliers"]:
                failures.append("insufficient_global_inliers")
            if group != "initial_fit" and row["global"].get("pnp_positive_depth_fraction") != 1:
                failures.append("global_inlier_positive_depth")
            if entry["local_support"] < MIN_SUPPORT["withheld_panel"]:
                failures.append("insufficient_withheld_panel_support")
            if entry["near_line_support"] < MIN_SUPPORT["withheld_near_line"]:
                failures.append("insufficient_withheld_line_neighborhood_support")
            if min(entry["support_span"] or (0.,)) < MIN_SUPPORT["panel_span_per_axis"]:
                failures.append("insufficient_spatial_spread")
            if not measurable:
                failures.append("stroke_width_unmeasurable")
            scopes = {"panel": local["withheld_native_px"], "near_line": local["withheld_near_line_native_px"]}
            entry["withheld"] = {}
            if label == selected["label"]:
                polygon = np.asarray(reference["polygon_native_px"], dtype=np.float32)
                global_path = out / "points" / f"{label}_global.npz"
                with np.load(raw_path) as points, np.load(global_path) as seed_points:
                    fit_points = np.vstack([points["observed_fit"][points["fit_retained"]],
                                            seed_points["observed"][seed_points["inlier"]]])
                gap = -max(cv2.pointPolygonTest(polygon, tuple(point), True) for point in fit_points)
                entry["scoring_line_min_distance_to_pose_fit_center_px"] = gap
                if gap < 18.:
                    failures.append("scoring_line_within_pose_fit_patch_margin")
            for scope, metrics in scopes.items():
                if not metrics or not measurable:
                    continue
                ratios = {"median": metrics["median"] / bound, "p90": metrics["p90"] / bound,
                          "signed_xy": [value / bound for value in metrics["signed_xy"]]}
                nominal = {"median": metrics["median"] / width, "p90": metrics["p90"] / width,
                           "signed_xy": [value / width for value in metrics["signed_xy"]]}
                entry["withheld"][scope] = {"native_px": metrics, "stroke_ratio": nominal,
                                             "conservative_stroke_ratio": ratios}
                if calibration["median_ratio_limit"] is None:
                    failures.append("no_empirical_pose_tolerance")
                    continue
                if ratios["median"] > calibration["median_ratio_limit"]:
                    failures.append(f"{scope}_median")
                if ratios["p90"] > calibration["p90_ratio_limit"]:
                    failures.append(f"{scope}_p90")
                if max(abs(value) for value in ratios["signed_xy"]) > calibration["max_abs_signed_xy_ratio"]:
                    failures.append(f"{scope}_signed_bias")
        entry["reasons"] = list(dict.fromkeys(failures))
        entry["qualified"] = not failures
        diagnostics.append(entry)
        if not failures and not group.startswith("initial_"):
            raster_k = k.copy()
            raster_k[:2, 2] += .5
            packet = {"frame_id": frame, "role": group, "image_path": record["image_path"],
                      "image_file_sha256": record["image_file_sha256"], "image_size": list(SIZE),
                      "world_to_camera": np.vstack((pose, [0., 0., 0., 1.])).tolist(),
                      "opencv_K": k.tolist(), "gsplat_K_native": raster_k.tolist(),
                      "distortion_coefficients": None}
            if group == "development_reference":
                packet.update(score_mask=reference["score_mask"], score_mask_sha256=reference["score_mask_sha256"],
                              crop_homography_native=(np.array(reference["native_to_upright_then_crop_homography"])
                                                      @ UPRIGHT).tolist(), crop_dimensions_px=reference["crop_dimensions_px"])
            else:
                assert sha(Path(record["valid_mask"]["path"])) == record["valid_mask"]["sha256"]
                packet.update(valid_mask=record["valid_mask"], assigned_arms=record["assigned_arms"])
            accepted.append(packet)
    protocol = read(STAGE1 / "protocol.json")
    order = protocol["roles"]["supplemental"]["candidate_order"]
    by_frame = {row["frame_id"]: row for row in accepted}
    targeted = [by_frame[frame] for frame in order["targeted"] if frame in by_frame]
    wide = [by_frame[frame] for frame in order["extra_wide"] if frame in by_frame]
    matched = min(len(targeted), len(wide))
    qualified_reference = by_frame.get(selected["frame_id"])
    real_gate = matched >= MIN_SUPPORT["minimum_usable_photos_per_group"] and qualified_reference is not None
    write(out / "qualified_cameras.json", {"stage3_booth_gate": "PASS" if real_gate else "BLOCKED",
                                          "matched_qualified_count_per_group": matched,
                                          "required_count_per_group": MIN_SUPPORT["minimum_usable_photos_per_group"],
                                          "targeted": targeted[:matched], "extra_wide": wide[:matched],
                                          "qualified_unmatched": targeted[matched:] + wide[matched:],
                                          "scoring_camera": qualified_reference})
    write(out / "qualification.json", diagnostics)
    summary = []
    for row in diagnostics:
        panel = row.get("withheld", {}).get("panel", {})
        near = row.get("withheld", {}).get("near_line", {})
        summary.append({"frame_id": row["frame_id"], "capture": row["label"].split("_")[0],
                        "role": row["role"], "control_only": row["control_only"],
                        "global_inliers": row["global_inliers"], "local_support": row.get("local_support"),
                        "near_line_support": row.get("near_line_support"),
                        "stroke_width_native_px": row.get("stroke_width", {}).get("median_px"),
                        "panel_median_native_px": panel.get("native_px", {}).get("median"),
                        "panel_p90_native_px": panel.get("native_px", {}).get("p90"),
                        "near_line_median_native_px": near.get("native_px", {}).get("median"),
                        "near_line_p90_native_px": near.get("native_px", {}).get("p90"),
                        "near_line_median_stroke_ratio": near.get("stroke_ratio", {}).get("median"),
                        "near_line_p90_stroke_ratio": near.get("stroke_ratio", {}).get("p90"),
                        "qualified": row["qualified"], "reasons": ", ".join(row["reasons"])})
    with (out / "registration_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for row in diagnostics:
        print(row["label"], row["registration_status"], row.get("withheld"), row["reasons"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    initial = read(STAGE1 / "initial_inputs.json")
    registrations = read(args.output / "registration.json")
    assert len(registrations) == 15 + len(DEVELOPMENT)
    write(args.output / "camera_conventions.json", camera_convention(initial, SIZE))
    write(args.output / "lens_diagnostic.json", lens_diagnostic(registrations, args.output))
    evaluate(args.output, registrations, initial)


if __name__ == "__main__":
    main()
