"""Score the fixed Split or Rescan pilot, including room views and native replay controls."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np
from skimage.metrics import structural_similarity
import torch

from register_split_or_rescan_stage2 import STAGE1, read, sha, write
from requalify_split_or_rescan_line import OUTPUT as QUALIFICATION
from run_split_or_rescan_stage3 import (
    ARMS, HORIZONS, OUTPUT, PROBE, SEED, UPDATES, csv_rows, load_png, render, ssim_map,
)
from iphone_rescan_a05 import load_scan
from score_split_or_rescan_stage2 import centered_crop, cer, ocr
from stray_painter import camera_arrays


CONTRASTS = {"B-A": {"B": 1, "A": -1}, "D-C": {"D": 1, "C": -1}, "C-A": {"C": 1, "A": -1},
             "D-B": {"D": 1, "B": -1}, "C-E": {"C": 1, "E": -1},
             "D-B-C+A": {"D": 1, "B": -1, "C": -1, "A": 1}}


def image(path, data):
    if not cv2.imwrite(str(path), data):
        raise OSError(f"Could not write {path}")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def psnr(mse):
    return -10 * np.log10(mse) if mse > 0 else 99.


def rgb_digest(rgb):
    return hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()


def crop_score(crop, source, mask, answer):
    observed = cv2.imread(str(crop), cv2.IMREAD_GRAYSCALE)
    # Keep the OCR background fixed if a future qualified crop has masked pixels.
    filtered = np.where(mask, observed, 255).astype(np.uint8)
    raw = ocr(filtered)
    error = (observed[mask].astype(np.float64) - source[mask]) / 255.
    _, ssim = structural_similarity(source, observed, data_range=255, full=True)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    # Ignore Canny edges at the boundary of the frozen scoring mask.
    a = cv2.Canny(observed, 50, 120) > 0
    b = cv2.Canny(source, 50, 120) > 0
    exact = 2 * (a & b & mask).sum() / max(1, (a & mask).sum() + (b & mask).sum())
    a &= mask
    b &= mask
    disk = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    precision = (a & (cv2.dilate(b.astype(np.uint8), disk) > 0)).sum() / max(1, a.sum())
    recall = (b & (cv2.dilate(a.astype(np.uint8), disk) > 0)).sum() / max(1, b.sum())
    tolerant = 2 * precision * recall / max(1e-8, precision + recall)
    return {"render_sha256": sha(crop), "ocr_raw": raw, "ocr_exact": int(raw == answer),
            "cer": cer(raw, answer), "psnr_db": float(psnr(np.mean(error ** 2))),
            "ssim": float(ssim[inner].mean()), "stroke_edge_error": float(1 - tolerant),
            "exact_edge_f1": float(exact), "valid_pixels": int(mask.sum()), "failure_reason": ""}


def room_mask(size, pose, camera, world):
    xyz = world @ pose[:3, :3].T + pose[:3, 3]
    points = []
    near = .05
    for p, q in zip(xyz, np.roll(xyz, -1, axis=0)):
        if p[2] >= near:
            points.append(p)
        if (p[2] >= near) != (q[2] >= near):
            points.append(p + (near - p[2]) / (q[2] - p[2]) * (q - p))
    excluded = np.zeros(size[::-1], dtype=np.uint8)
    if len(points) >= 3:
        projected = np.asarray(points) @ camera.T
        uv = projected[:, :2] / projected[:, 2:3]
        polygon = np.rint(np.clip(uv, -1e6, 1e6)).astype(np.int32)
        cv2.fillConvexPoly(excluded, polygon, 1)
        excluded = cv2.dilate(excluded, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49)))
    return excluded == 0


@torch.no_grad()
def score_room(out, protocol):
    size, images, cameras, _ = load_scan(STAGE1, load_mesh=False)
    views, ks, _ = camera_arrays(cameras, size)
    heldout = protocol["scoring"]["heldout_room_ids"]
    if heldout != cameras["heldout"].tolist():
        raise ValueError("Room scoring split changed since the protocol freeze")
    save_ids = set(protocol["scoring"]["saved_room_ids"])
    with (STAGE1 / "capture_manifest.jsonl").open(encoding="utf-8") as stream:
        ledger = [json.loads(line) for line in stream]
    reference_hashes = {row["frame_id"]: row["rgb_sha256"] for row in ledger if row["split"] == "initial_development"}
    predictions = out / "room_views"
    predictions.mkdir(exist_ok=True)
    world = np.asarray(protocol["room_panel_corners_m"])
    pose_cpu, k_cpu = views.cpu().numpy(), ks.cpu().numpy()
    rows = []
    for arm in ("pre",) + ARMS:
        print(f"Scoring 76 room views for {arm}", flush=True)
        models = PROBE / "before_first_refinement.pt" if arm == "pre" else out / arm / "final.pt"
        saved = torch.load(models, map_location="cpu", weights_only=True)
        params = {key: value.cuda() for key, value in saved["params"].items()}
        for frame in heldout:
            gt = images.native[frame]
            gt_hash = rgb_digest(gt)
            if gt_hash != reference_hashes[frame]:
                raise ValueError(f"RGB cache mismatch for held-out room frame {frame}")
            rgb = torch.from_numpy(np.array(gt)).cuda()[None].float() / 255.
            pred, _, _ = render(params, views[frame], ks[frame], size)
            pred = pred.clamp(0, 1)
            err = ((rgb - pred) ** 2).mean(dim=-1)[0]
            ssim = ssim_map(pred, rgb, train=False).mean(dim=1)[0]
            k_cv = k_cpu[frame].copy()
            k_cv[:2, 2] -= .5
            outside = room_mask(size, pose_cpu[frame], k_cv, world)
            outside_cuda = torch.from_numpy(outside).cuda()
            valid_interior = outside_cuda[5:-5, 5:-5]
            raw = pred[0].mul(255).round().byte().cpu().numpy()
            if frame in save_ids:
                if arm == "pre":
                    image(predictions / f"reference_{frame:06}.png", cv2.cvtColor(gt, cv2.COLOR_RGB2BGR))
                    image(predictions / f"mask_{frame:06}.png", outside.astype(np.uint8) * 255)
                image(predictions / f"{arm}_{frame:06}.png", cv2.cvtColor(raw, cv2.COLOR_RGB2BGR))
            center_n = int(valid_interior.sum())
            rows.append({"arm": arm, "seed": SEED, "frame": frame, "reference_rgb_sha256": gt_hash,
                         "render_rgb_sha256": rgb_digest(raw), "off_target_valid_pixels": int(outside.sum()),
                         "off_target_valid_ssim_centers": center_n, "room_psnr_db": float(psnr(float(err.mean()))),
                         "room_ssim": float(ssim[5:-5, 5:-5].mean()),
                         "off_target_psnr_db": float(psnr(float(err[outside_cuda].mean()))) if outside.any() else "",
                         "off_target_ssim": float(ssim[5:-5, 5:-5][valid_interior].mean()) if center_n else "",
                         "failure_reason": "" if outside.any() and center_n else "no off-target pixels or SSIM centers"})
        del params, saved
    csv_rows(out / "room_scores.csv", rows)
    comparable = {frame for frame in heldout if all(not row["failure_reason"] for row in rows if row["frame"] == frame)}
    if not comparable:
        raise ValueError("No comparable off-target room views")
    room_metrics = ("room_psnr_db", "room_ssim", "off_target_psnr_db", "off_target_ssim")
    aggregate = {}
    for arm in ("pre",) + ARMS:
        same = [row for row in rows if row["arm"] == arm and row["frame"] in comparable]
        aggregate[arm] = {key: float(np.mean([row[key] for row in same])) for key in room_metrics}
        aggregate[arm]["shared_room_views"] = len(same)
    return rows, aggregate


def replay_checks(out, protocol, receipts, scores, rooms):
    tolerance = protocol["replay_tolerances"]
    baseline = receipts["A_live"]
    rows = []
    keys = ("growth", "camera_order_sha256", "initial_updates", "supplemental_updates", "optimizer_steps_after",
            "lr_after", "final_gaussians")
    for arm in ("A", "A_repeat"):
        check = receipts[arm]
        with np.load(out / "A_live/growth_ids.npz") as original, np.load(out / arm / "growth_ids.npz") as restored:
            matching_ids = all(np.array_equal(original[name], restored[name]) for name in
                               ("eligible", "native", "selected", "displaced"))
        compare_folders = ("A_live", arm)
        live_rooms = {row["frame"]: row for row in rooms if row["arm"] == "A_live"}
        restore_rooms = {row["frame"]: row for row in rooms if row["arm"] == arm}
        room_max_db = max(abs(live_rooms[id]["off_target_psnr_db"] - restore_rooms[id]["off_target_psnr_db"])
                          for id in live_rooms if not live_rooms[id]["failure_reason"])
        room_max_ssim = max(abs(live_rooms[id]["off_target_ssim"] - restore_rooms[id]["off_target_ssim"])
                            for id in live_rooms if not live_rooms[id]["failure_reason"])
        for horizon in ("pre", *HORIZONS):
            name = "pre.png" if horizon == "pre" else f"crop_{horizon:04}.png"
            crops = [cv2.imread(str(out / folder / name), cv2.IMREAD_GRAYSCALE).astype(np.float64)
                     for folder in compare_folders]
            delta = np.abs(crops[0] - crops[1])
            a, b = [scores[(folder, horizon)] for folder in compare_folders]
            hash1, hash2 = [item["pre_state_sha256"] if horizon == "pre"
                            else item["snapshots"][str(horizon)]["shared_state_sha256"] for item in (baseline, check)]
            score_delta = {metric: abs(a[metric] - b[metric]) for metric in ("psnr_db", "ssim", "stroke_edge_error")}
            score_match = (a["ocr_raw"] == b["ocr_raw"] and a["cer"] == b["cer"] and
                           score_delta["psnr_db"] <= tolerance["psnr_db"] and score_delta["ssim"] <= tolerance["ssim"] and
                           score_delta["stroke_edge_error"] <= tolerance["edge_f1"])
            passed = (matching_ids and all(check[key] == baseline[key] for key in keys) and
                      delta.max() <= tolerance["max_crop_pixel_error"] and delta.mean() <= tolerance["mean_crop_pixel_error"] and
                      score_match and room_max_db <= tolerance["psnr_db"] and room_max_ssim <= tolerance["ssim"])
            rows.append({"arm": arm, "horizon": horizon, "passed": bool(passed), "ids_exact": matching_ids,
                         "operations_and_schedule_exact": all(check[key] == baseline[key] for key in keys),
                         "state_sha256_exact": hash1 == hash2, "live_state_sha256": hash1, "restored_state_sha256": hash2,
                         "crop_hash_exact": a["render_sha256"] == b["render_sha256"], "max_pixel_error": int(delta.max()),
                         "mean_pixel_error": float(delta.mean()), "ocr_exact_agreement": a["ocr_raw"] == b["ocr_raw"],
                         "psnr_difference_db": score_delta["psnr_db"], "ssim_difference": score_delta["ssim"],
                         "one_pixel_edge_f1_difference": score_delta["stroke_edge_error"],
                         "max_room_off_target_psnr_difference_db": room_max_db,
                         "max_room_off_target_ssim_difference": room_max_ssim})
    csv_rows(out / "replay_checks.csv", rows)
    return rows


def parent_support_before_fork(out, protocol, native_mask):
    """Localize the predeclared selections in the scoring line after all branches are frozen."""
    from gsplat.cuda._wrapper import rasterize_top_contributing_gaussian_ids

    packet = protocol["score_reference"]
    params = torch.load(PROBE / "before_first_refinement.pt", map_location="cpu", weights_only=True)["params"]
    params = {key: value.cuda() for key, value in params.items()}
    pose = torch.tensor(packet["world_to_camera"], device="cuda", dtype=torch.float32)
    k = torch.tensor(packet["gsplat_K_native"], device="cuda", dtype=torch.float32)
    mask = torch.from_numpy(native_mask > 0).cuda()
    with np.load(out / "allocation.npz") as allocation:
        groups = {key: allocation[key].copy() for key in ("native_ids", "added_ids", "eligible_ids")}
    with torch.no_grad():
        _, _, info = render(params, pose, k, tuple(packet["image_size"]))
        ids, weights = rasterize_top_contributing_gaussian_ids(
            means2d=info["means2d"], conics=info["conics"], opacities=info["opacities"],
            tile_offsets=info["isect_offsets"], flatten_ids=info["flatten_ids"],
            image_width=info["width"], image_height=info["height"], tile_size=info["tile_size"],
            num_depth_samples=8)
        packed_ids, weights = ids[0][mask], weights[0][mask]
        global_ids = torch.full_like(packed_ids, -1, dtype=torch.int64)
        valid = packed_ids >= 0
        global_ids[valid] = info["gaussian_ids"][packed_ids[valid].long()].long()
    visible_ids = global_ids.cpu().numpy()
    pixel_mass = weights.cpu().numpy()
    total = float(pixel_mass.sum(dtype=np.float64))
    coverage = {}
    for label, parents in groups.items():
        selected = np.isin(visible_ids, parents)
        coverage[label] = {"total_parents": len(parents), "parents_visible": len(np.unique(visible_ids[selected])),
                           "supported_pixels": int(selected.any(axis=-1).sum()),
                           "fraction_line_weight_mass": float(pixel_mass[selected].sum(dtype=np.float64) / max(total, 1e-8))}
    write(out / "line_parent_support.json", {"post_hoc": True, "frame": packet["frame_id"], "k": 8,
                                             "line_mask_pixels": len(visible_ids), "line_visible_weight_pixel_mass": total,
                                             "coverage": coverage})


def photo_audit(out, protocol):
    handoff = read(QUALIFICATION / "qualified_cameras.json")
    checks = {row["frame"]: row for row in read(QUALIFICATION / "pose_qualification.json")}
    overlays = out / "pose_overlays"
    overlays.mkdir(exist_ok=True)
    rows, diversity = [], []
    for group in ("extra_wide", "targeted", "scoring_camera"):
        group_records = [handoff[group]] if group == "scoring_camera" else handoff[group]
        poses = []
        for row in group_records:
            frame = row["frame_id"]
            raw = load_png(row["image_path"], row["image_file_sha256"], cv2.IMREAD_GRAYSCALE)
            check = checks[frame]
            mask_path = row["score_mask"] if group == "scoring_camera" else row["valid_mask"]["path"]
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
            line_mask = np.zeros(raw.shape, dtype=np.uint8)
            poly = np.rint(check["line_crop_native"]).astype(np.int32)
            cv2.fillConvexPoly(line_mask, poly, 1)
            selected = (line_mask > 0) & mask
            rows.append({"group": group, "frame": frame, "loss_valid_pixels": int(mask.sum()),
                         "ssim_valid_centers": protocol["supplemental_pixels"].get(str(frame), {}).get("ssim_centers", ""),
                         "line_pixels_within_mask": int(selected.sum()),
                         "line_projected_area_px2": float(cv2.contourArea(poly)),
                         "line_median_stroke_px": check["median_stroke_px"],
                         "line_focus_laplacian_variance": float(cv2.Laplacian(raw, cv2.CV_64F)[selected].var()),
                         "line_gray_median": float(np.median(raw[selected])),
                         "pose_near_line_median_px": check["near_line"]["median"],
                         "pose_near_line_p90_px": check["near_line"]["p90"]})
            poses.append(np.asarray(row["world_to_camera"]))
            name = f"{frame:06}.jpg"
            shutil.copy2(QUALIFICATION / "overlays" / name, overlays / name)
        if len(poses) == 2:
            a, b = poses
            center_a = -a[:3, :3].T @ a[:3, 3]
            center_b = -b[:3, :3].T @ b[:3, 3]
            angle = np.degrees(np.arccos(np.clip((np.trace(a[:3, :3] @ b[:3, :3].T) - 1) / 2, -1, 1)))
            diversity.append({"group": group, "separation_m": float(np.linalg.norm(center_a - center_b)),
                              "rotation_deg": float(angle), "distinct_images": 2})
    csv_rows(out / "photo_audit.csv", rows)
    csv_rows(out / "photo_diversity.csv", diversity)


def sheets(out, protocol):
    crop_rows = []
    for label, path in [("Reference", out / "source_crop.png"), ("Pre-event", out / "A/pre.png")] + [
            (arm, out / arm / f"crop_{UPDATES:04}.png") for arm in "ABCDE"]:
        crop = cv2.imread(str(path), cv2.IMREAD_COLOR)
        zoom = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        row = np.full((72, zoom.shape[1] + 140, 3), 248, dtype=np.uint8)
        row[10:10 + zoom.shape[0], 134:134 + zoom.shape[1]] = zoom
        cv2.putText(row, label, (8, 43), cv2.FONT_HERSHEY_SIMPLEX, .60, (25, 25, 25), 1, cv2.LINE_AA)
        crop_rows.append(row)
    image(out / "matched_crops.png", np.concatenate(crop_rows))
    room_rows = []
    for frame in protocol["scoring"]["saved_room_ids"]:
        tiles = []
        for arm in ("reference", "pre", "A", "B", "C", "D", "E"):
            path = out / "room_views" / f"{arm}_{frame:06}.png"
            picture = cv2.rotate(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.ROTATE_90_CLOCKWISE)
            tile = np.full((262, 180, 3), 245, dtype=np.uint8)
            tile[22:] = cv2.resize(picture, (180, 240), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, f"{arm}  {frame}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .48, (20, 20, 20), 1, cv2.LINE_AA)
            tiles.append(tile)
        room_rows.append(np.concatenate(tiles, axis=1))
    image(out / "matched_room_views.jpg", np.concatenate(room_rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    out = parser.parse_args().output
    start = time.perf_counter()
    protocol = read(out / "protocol.json")
    if not read(out / "training_complete.json")["all_completed"]:
        raise ValueError("The five trained arms and two replay controls must complete before scoring")
    if protocol["scoring"]["ocr"] != subprocess.check_output(["tesseract", "--version"], text=True).strip():
        raise ValueError("OCR build changed after the training protocol freeze")
    reference = protocol["reference_definition"]
    width, height = reference["dimensions_px"]
    native_mask = load_png(reference["score_mask"], reference["score_mask_sha256"], cv2.IMREAD_GRAYSCALE)
    mask = cv2.warpPerspective(native_mask, np.asarray(reference["crop_homography_native"]), (width, height),
                               flags=cv2.INTER_NEAREST) > 0
    image(out / "rectified_score_mask.png", mask.astype(np.uint8) * 255)
    source_path = out / "source_crop.png"
    source = load_png(source_path, protocol["source_crop_sha256"], cv2.IMREAD_GRAYSCALE)
    answer = reference["answer"]
    reference_scores = crop_score(source_path, source, mask, answer)
    if not reference_scores["ocr_exact"]:
        raise ValueError("The fixed, masked scoring crop of the reference is no longer readable")
    target = {"seed": SEED, "frame": reference["source_frame"],
              "reference_source_sha256": reference["source_image_file_sha256"], "reference_crop_sha256": sha(source_path)}
    lines = [{"arm": "source", "horizon": "source", **target, **reference_scores}]
    receipts = {arm: read(out / arm / "receipt.json") for arm in ARMS}
    for arm in ARMS:
        for horizon, name in [("pre", "pre.png"), *[(h, f"crop_{h:04}.png") for h in HORIZONS]]:
            result = crop_score(out / arm / name, source, mask, answer)
            expected = receipts[arm]["pre_crop_sha256"] if horizon == "pre" else receipts[arm]["snapshots"][str(horizon)]["crop_sha256"]
            if result["render_sha256"] != expected:
                raise ValueError(f"Score render changed for {arm}, {horizon}")
            lines.append({"arm": arm, "horizon": horizon, **target, **result})
    csv_rows(out / "line_scores.csv", lines)
    keys = {(row["arm"], row["horizon"]): row for row in lines}
    photo_audit(out, protocol)
    parent_support_before_fork(out, protocol, native_mask)
    rooms, aggregate = score_room(out, protocol)
    replay = replay_checks(out, protocol, receipts, keys, rooms)
    final = []
    for arm in "ABCDE":
        runtime = receipts[arm]
        final.append({**keys[arm, UPDATES], **aggregate[arm], **{key: runtime[key] for key in (
            "swaps", "initial_updates", "supplemental_updates", "final_gaussians", "continuation_seconds",
            "peak_vram_allocated_bytes", "peak_vram_reserved_bytes")}})
    csv_rows(out / "scores.csv", final)
    comparison_rows = []
    for horizon in HORIZONS:
        scores = {arm: keys[arm, horizon] for arm in "ABCDE"}
        q = {arm: {"exact_gain_pp": 100 * row["ocr_exact"], "cer_reduction_pp": -100 * row["cer"],
                   "local_psnr_db": row["psnr_db"], "local_ssim": row["ssim"],
                   "stroke_edge_f1": 1 - row["stroke_edge_error"]} for arm, row in scores.items()}
        if horizon == UPDATES:
            for arm in q:
                q[arm].update({name: value for name, value in aggregate[arm].items() if name != "shared_room_views"})
        for name, coefs in CONTRASTS.items():
            row = {"horizon": horizon, "contrast": name, **{
                metric: sum(coef * q[arm][metric] for arm, coef in coefs.items()) for metric in q["A"]}}
            for metric in ("room_psnr_db", "room_ssim", "off_target_psnr_db", "off_target_ssim"):
                row.setdefault(metric, "")
            comparison_rows.append(row)
    csv_rows(out / "contrasts.csv", comparison_rows)
    failures = []
    preflight = out.with_name(out.name + "_attempt1_preflight") / "training.log"
    if preflight.is_file():
        failures.append({"scope": "preflight", "item": "attempt 1",
                         "reason": "Wrong metadata file for frozen panel corners; zero training updates."})
    handoff = read(QUALIFICATION / "qualified_cameras.json")
    records = read(QUALIFICATION / "pose_qualification.json")
    for row in records:
        if not row["qualified"]:
            failures.append({"scope": "qualification", "item": row["frame"], "reason": "; ".join(row["reasons"])})
    for frame in (3248, 3296, 3440):
        failures.append({"scope": "scoring_reference", "item": frame,
                         "reason": "Excluded in Stage 1 for source blur (3248/3296) or pose and line OCR (3440)."})
    for row in handoff["unmatched_qualified"]:
        failures.append({"scope": "reserve", "item": row["frame_id"], "reason": "Qualified reserve; pair already filled."})
    for row in final:
        if not row["ocr_exact"]:
            failures.append({"scope": "recognition", "item": row["arm"],
                             "reason": "Final render did not exactly reproduce the verified source line."})
    for row in replay:
        if not row["passed"]:
            failures.append({"scope": "replay", "item": f"{row['arm']} {row['horizon']}",
                             "reason": "Replay outside frozen tolerance; confirm the relevant check before interpreting."})
    csv_rows(out / "failure_ledger.csv", failures)
    sheets(out, protocol)
    write(out / "scoring_summary.json", {
        "reference_read_exactly": bool(reference_scores["ocr_exact"]), "expected_text": answer,
        "replay_passed": all(row["passed"] for row in replay),
        "replay_state_hashes_exact": all(row["state_sha256_exact"] for row in replay),
        "endpoints": final, "initial_prefix_room_scores": aggregate["pre"],
        "room_views": len(protocol["scoring"]["heldout_room_ids"]),
        "scoring_wall_seconds": time.perf_counter() - start, "analysis_script_sha256": sha(Path(__file__))})
    print("Scoring complete", flush=True)


if __name__ == "__main__":
    main()

