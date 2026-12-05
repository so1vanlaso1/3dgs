"""Evaluate frame-939 direct projection and wall-0.25 Gaussian renders on wider dev poses."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization

from audit_split_or_rescan_stage4_archive import held_out_flow
from prepare_split_or_rescan_booth_joint import TARGETS, native as to_native
from register_split_or_rescan_stage2 import project, read
from run_split_or_rescan_booth_joint import BoothText, capture_camera
from run_split_or_rescan_booth_stroke_init import DEVELOPMENT
from run_split_or_rescan_stage3 import load_png, render, render_state
from score_split_or_rescan_booth_projection import geometry, warp_crop
from score_split_or_rescan_stage2 import cer, ocr
from screen_split_or_rescan_booth_right import DIMENSIONS, rectify, sharpness

BOOTH_DIR = Path("results/split_or_rescan/stage4_booth_joint_20261130")
SELECTION_PATH = Path("results/split_or_rescan/stage4_booth_right_photo_coverage_screen_20261201/selection.json")
PLANE_INIT_DIR = Path("results/split_or_rescan/stage4_booth_right_plane_init_20261201")
FROZEN_REPLAY_DIR = Path("results/split_or_rescan/stage4_booth_right_frozen_replay_20261201")
LATE_REPLAY_DIR = Path("results/split_or_rescan/stage4_booth_right_late_replay_20261201")
OUTPUT_DIR = Path("results/split_or_rescan/stage4_booth_right_wider_dev_20261201")

BASELINE_DEV = tuple(int(x) for x in DEVELOPMENT)
WIDER_DEV = (12000, 3270, 12042, 3306, 12030, 3540, 684, 11724, 11682, 10446, 11382, 11412)
ALL_DEV = BASELINE_DEV + WIDER_DEV
SEEDS = (43, 71, 101)
ARMS = ("original", "photos")


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    """Write formatted JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a non-empty list of flat dicts to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def highpass_align(target: np.ndarray, ref: np.ndarray, rx: int = 22, ry: int = 10) -> tuple[float, float, int, int]:
    """Return zero-shift correlation, peak correlation, and pixel shift of target vs ref."""
    a = target.astype(np.float32) - cv2.GaussianBlur(target.astype(np.float32), (0, 0), 2)
    b = ref.astype(np.float32) - cv2.GaussianBlur(ref.astype(np.float32), (0, 0), 2)
    corr = cv2.matchTemplate(a, b[ry:-ry, rx:-rx], cv2.TM_CCOEFF_NORMED)
    _, pk, _, (x, y) = cv2.minMaxLoc(corr)
    return float(corr[ry, rx]), float(pk), int(x - rx), int(y - ry)


def crop_psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Compute 8-bit grayscale PSNR in dB."""
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse < 1e-9 else float(10.0 * np.log10((255.0 ** 2) / mse))


def pose_geometry_metrics(pose: np.ndarray, center: np.ndarray, u_dir: np.ndarray, v_dir: np.ndarray, normal: np.ndarray) -> dict[str, float]:
    """Compute distance, incidence, azimuth, and elevation of a 3x4 w2c pose relative to the line plane."""
    cam = -pose[:, :3].T @ pose[:, 3]
    vec = cam - center
    dist = float(np.linalg.norm(vec))
    cos_inc = float(np.clip((vec @ normal) / max(dist, 1e-9), -1.0, 1.0))
    return {
        "distance_m": dist,
        "incidence_deg": float(np.degrees(np.arccos(cos_inc))),
        "azimuth_deg": float(np.degrees(np.arctan2(vec @ u_dir, vec @ normal))),
        "elevation_deg": float(np.degrees(np.arctan2(vec @ v_dir, vec @ normal))),
    }


def render_crop(
    model: dict[str, torch.Tensor],
    pose: np.ndarray,
    k_opencv: np.ndarray,
    crop_h: np.ndarray,
    size: tuple[int, int],
    *,
    subset: torch.Tensor | None = None,
    bg_rgb: np.ndarray | None = None,
    op_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render full or subset Gaussians to grayscale line crop and warped alpha map."""
    view = torch.eye(4, device="cuda", dtype=torch.float32)
    view[:3, :] = torch.from_numpy(pose).float().cuda()
    k_gpu = torch.from_numpy(k_opencv).float().cuda()
    k_gpu[:2, 2] += 0.5
    with torch.no_grad():
        if subset is None and bg_rgb is None and op_override is None:
            rgb, alpha, _ = render(model, view, k_gpu, size)
        else:
            means, quats, scales, op, sh = render_state(model)
            cols = (sh[:, 0] * 0.28209479177387814 + 0.5).clamp_min(0)
            if subset is not None:
                means, quats, scales, op, cols = means[subset], quats[subset], scales[subset], op[subset], cols[subset]
            if op_override is not None:
                op = torch.full_like(op, op_override)
            kw = {"backgrounds": cols.new_tensor(bg_rgb)[None]} if bg_rgb is not None else {}
            rgb, alpha, _ = rasterization(
                means, quats, scales, op, cols, view[None], k_gpu[None], *size,
                packed=True, near_plane=0.05, far_plane=20.0, **kw,
            )
    if rgb.ndim == 4:
        rgb = rgb[0]
    if alpha.ndim == 4:
        alpha = alpha[0]
    img_u8 = rgb.clamp(0, 1).mul(255).round().byte().cpu().numpy()
    gray_crop = cv2.warpPerspective(cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY), crop_h, DIMENSIONS["line"], flags=cv2.INTER_LINEAR)
    al_crop = cv2.warpPerspective(alpha[..., 0].cpu().numpy(), crop_h, DIMENSIONS["line"], flags=cv2.INTER_LINEAR)
    return gray_crop, al_crop


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frozen = read(BOOTH_DIR / "input_freeze.json")
    selected = read(SELECTION_PATH)
    frozen["panels"]["right"]["roles"]["targeted"] = selected["selected_right_pair"]
    frozen["panels"]["right"]["cameras"]["targeted"] = selected["right_cameras"]
    booth = BoothText(BOOTH_DIR, frozen)

    # Verify wall-0.25 provenance, checkpoint hashes, and strict holdout separation
    combined_decision = read(LATE_REPLAY_DIR / "combined/decision.json")
    combined_gate = read(LATE_REPLAY_DIR / "combined/development_gate.json")
    combined_receipt = read(LATE_REPLAY_DIR / "combined/development_receipt.json")
    wall_gate = read(LATE_REPLAY_DIR / "wall_0.25/development_gate.json")
    wall_weight = float(combined_receipt.get("wall_weight", 0.25))
    if abs(wall_weight - 0.25) > 1e-9 or not wall_gate.get("passes", False):
        raise RuntimeError(f"Expected passing wall_weight=0.25, got wall_weight={wall_weight}, passes={wall_gate.get('passes')}")
    if sorted(combined_decision.get("room_pass_seeds", [])) != [43, 71, 101] or combined_decision.get("stage5_gate_met", True):
        raise RuntimeError(f"Unexpected Stage 4 decision state: {combined_decision}")
    for key_id, expected_sha in combined_gate.get("endpoint_sha256", {}).items():
        seed_s, arm_s = key_id.split("/")
        actual_sha = sha256_file(LATE_REPLAY_DIR / f"combined/seed{seed_s}/{arm_s}/model.pt")
        if actual_sha != expected_sha:
            raise RuntimeError(f"SHA mismatch for combined/{key_id}: {actual_sha} != {expected_sha}")

    holdout = set(int(x) for x in booth.room) | {7795, 11702, 10022, 2277, 118}
    targeted_ids = {int(k) for k in booth.setup["right"]["cameras"]["targeted"]}
    if not set(ALL_DEV).issubset(set(int(x) for x in booth.fit)):
        raise RuntimeError("Selected dev views must belong exclusively to booth.fit")
    if set(ALL_DEV) & holdout or set(ALL_DEV) & targeted_ids:
        raise RuntimeError("Holdout or targeted frame leakage detected in ALL_DEV")

    quad = booth.regions["right"]["line"]
    center = quad.mean(axis=0)
    basis = np.linalg.svd(quad - center, full_matrices=False)[2]
    normal = basis[2]
    a_id = booth.setup["right"]["anchor"]
    a_pose, a_k = capture_camera(booth.cameras, a_id)
    a_cam = -a_pose[:, :3].T @ a_pose[:, 3]
    if normal @ (a_cam - center) < 0:
        normal = -normal
    plane = (center, basis[:2].T, normal)
    u_dir = quad[1] - quad[0]
    u_dir /= np.linalg.norm(u_dir)
    v_dir = quad[3] - quad[0]
    v_dir /= np.linalg.norm(v_dir)

    panel_pts = np.asarray(list(booth.setup["right"]["quads_world"].values())).reshape(-1, 3)
    p_center = panel_pts.mean(axis=0)
    p_normal = np.linalg.svd(panel_pts - p_center, full_matrices=False)[2][2]
    if p_normal @ (a_cam - p_center) < 0:
        p_normal = -p_normal

    a_gray = cv2.cvtColor(booth.images[a_id].cpu().numpy(), cv2.COLOR_RGB2GRAY)
    cfg = TARGETS["right"]
    flow_region = to_native([[440, 196], [629, 197], [613, 581], [430, 596]])
    a_line = to_native(cfg["line"])
    a_heading = to_native(cfg["heading"])

    source = booth.setup["right"]["cameras"]["targeted"]["939"]
    src_bgr = load_png(source["image"], source["rgb_sha256"], cv2.IMREAD_COLOR)
    src_gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY)
    src_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)
    answer = booth.setup["right"]["answer"]

    # Step 1: Resolve poses and run frame-939 direct projection on baseline_4 + wider_12
    view_cache: dict[int, dict[str, object]] = {}
    view_rows: list[dict[str, object]] = []
    for f in ALL_DEV:
        group = "baseline_4" if f in BASELINE_DEV else "wider_12"
        pose_raw, k = capture_camera(booth.cameras, f)
        gray = cv2.cvtColor(booth.images[f].cpu().numpy(), cv2.COLOR_RGB2GRAY)
        flow = held_out_flow(
            a_gray, flow_region, a_line, a_heading, gray, k, pose_raw,
            p_center, p_normal, a_pose, a_k, reserve_near=True, near_pad=28, fit_band=195,
        )
        if flow is None:
            raise RuntimeError(f"held_out_flow failed on frame {f}")
        pose_flow, checks, _, _, n_fit = flow
        pose_aln = pose_raw if f in BASELINE_DEV else pose_flow

        cam_raw = -pose_raw[:, :3].T @ pose_raw[:, 3]
        cam_flow = -pose_flow[:, :3].T @ pose_flow[:, 3]
        shift_mm = float(np.linalg.norm(cam_flow - cam_raw) * 1000.0)
        geom_raw = pose_geometry_metrics(pose_raw, center, u_dir, v_dir, normal)
        geom_aln = pose_geometry_metrics(pose_aln, center, u_dir, v_dir, normal)

        uv_raw, _ = project(quad, pose_raw, k)
        ref_raw, ch_raw = rectify(gray, uv_raw, "line")
        px_w_raw = float(np.linalg.norm(uv_raw[1] - uv_raw[0]))
        h_raw, tuv_raw, _, err_raw = geometry(source, {"pose": pose_raw, "k_opencv": k}, *plane, ch_raw, DIMENSIONS["line"], booth.size)
        p939_raw, sup_raw = warp_crop(src_gray, h_raw, ch_raw, DIMENSIONS["line"], tuv_raw, native=True)

        uv_aln, _ = project(quad, pose_aln, k)
        ref_aln, ch_aln = rectify(gray, uv_aln, "line")
        px_w_aln = float(np.linalg.norm(uv_aln[1] - uv_aln[0]))
        h_aln, tuv_aln, _, err_aln = geometry(source, {"pose": pose_aln, "k_opencv": k}, *plane, ch_aln, DIMENSIONS["line"], booth.size)
        p939_aln, sup_aln = warp_crop(src_gray, h_aln, ch_aln, DIMENSIONS["line"], tuv_aln, native=True)

        chans = [warp_crop(ch_i, h_aln, ch_aln, DIMENSIONS["line"], tuv_aln, native=True)[0] for ch_i in cv2.split(src_rgb)]
        p939_rgb = cv2.merge(chans)
        bg_rgb = np.median(p939_rgb[p939_aln >= np.percentile(p939_aln, 80)], axis=0) / 255.0

        c0_raw, pk_raw, dx_raw, dy_raw = highpass_align(ref_raw, p939_raw, rx=24, ry=11)
        c0_aln, pk_aln, dx_aln, dy_aln = highpass_align(ref_aln, p939_aln, rx=10, ry=10)

        pred_ref_raw, pred_ref_aln = ocr(ref_raw), ocr(ref_aln)
        pred_939_raw, pred_939_aln = ocr(p939_raw), ocr(p939_aln)

        view_cache[f] = {
            "group": group, "pose_raw": pose_raw, "pose_aln": pose_aln, "k": k,
            "ch_raw": ch_raw, "ch_aln": ch_aln, "ref_raw": ref_raw, "ref_aln": ref_aln,
            "p939_raw": p939_raw, "p939_aln": p939_aln, "bg_rgb": bg_rgb, "geom_aln": geom_aln,
        }
        view_rows.append({
            "frame": f, "group": group, "pose_mode_for_aln": "stored_dev" if f in BASELINE_DEV else "held_out_flow",
            "distance_m": round(geom_aln["distance_m"], 3), "incidence_deg": round(geom_aln["incidence_deg"], 1),
            "azimuth_deg": round(geom_aln["azimuth_deg"], 1), "elevation_deg": round(geom_aln["elevation_deg"], 1),
            "proj_width_raw_px": round(px_w_raw, 1), "proj_width_aln_px": round(px_w_aln, 1),
            "flow_count": int(checks["count"]), "flow_median_px": round(float(checks["median"]), 3),
            "flow_p90_px": round(float(checks["p90"]), 3), "flow_shift_mm": round(shift_mm, 1),
            "ref_raw_exact": int(pred_ref_raw == answer), "ref_raw_cer": round(cer(pred_ref_raw, answer), 4),
            "ref_aln_exact": int(pred_ref_aln == answer), "ref_aln_cer": round(cer(pred_ref_aln, answer), 4),
            "ref_aln_sharpness": round(float(sharpness(ref_aln)), 1),
            "p939_raw_exact": int(pred_939_raw == answer), "p939_raw_cer": round(cer(pred_939_raw, answer), 4),
            "p939_raw_support": round(float(sup_raw.mean()), 4), "p939_raw_geom_err": round(float(err_raw), 5),
            "p939_aln_exact": int(pred_939_aln == answer), "p939_aln_cer": round(cer(pred_939_aln, answer), 4),
            "p939_aln_support": round(float(sup_aln.mean()), 4), "p939_aln_geom_err": round(float(err_aln), 5),
            "ref_vs_939_raw_c0": round(c0_raw, 3), "ref_vs_939_raw_pk": round(pk_raw, 3),
            "ref_vs_939_raw_dx": dx_raw, "ref_vs_939_raw_dy": dy_raw,
            "ref_vs_939_aln_c0": round(c0_aln, 3), "ref_vs_939_aln_pk": round(pk_aln, 3),
            "ref_vs_939_aln_dx": dx_aln, "ref_vs_939_aln_dy": dy_aln,
            "p939_aln_ocr": pred_939_aln, "ref_aln_ocr": pred_ref_aln,
        })

    # Step 2: Evaluate Gaussian renders across seeds and attribution stages
    c_t = torch.from_numpy(center).cuda().float()
    n_t = torch.from_numpy(normal).cuda().float()
    render_rows: list[dict[str, object]] = []
    sheet_tiles: dict[int, list[tuple[str, np.ndarray]]] = {f: [("ref_raw", view_cache[f]["ref_raw"]), ("ref_aln", view_cache[f]["ref_aln"]), ("939_aln", view_cache[f]["p939_aln"])] for f in ALL_DEV}

    checked_ckpts: dict[str, str] = {}
    for seed in SEEDS:
        with np.load(BOOTH_DIR / f"seed{seed}/reserved/allocation.npz") as alloc:
            body_idx = torch.from_numpy(alloc["right"][:1282].copy()).cuda()
        non_body = torch.ones(120064, dtype=torch.bool, device="cuda")
        non_body[body_idx] = False

        paths = {
            "plane_init": PLANE_INIT_DIR / f"seed{seed}/initialized/model.pt",
            "start_0": FROZEN_REPLAY_DIR / f"seed{seed}/start.pt",
            "mid550_original": LATE_REPLAY_DIR / f"text/seed{seed}/original/model.pt",
            "mid550_photos": LATE_REPLAY_DIR / f"text/seed{seed}/photos/model.pt",
            "combined_original": LATE_REPLAY_DIR / f"combined/seed{seed}/original/model.pt",
            "combined_photos": LATE_REPLAY_DIR / f"combined/seed{seed}/photos/model.pt",
        }
        models: dict[str, dict[str, torch.Tensor]] = {}
        for key, path in paths.items():
            checked_ckpts[f"seed{seed}_{key}"] = sha256_file(path)
            loaded = torch.load(path, map_location="cuda", weights_only=True)
            models[key] = loaded["params"] if key == "start_0" else loaded

        variants = [
            ("plane_init", "body_iso", "aln", None),
            ("plane_init", "body_iso_op20", "aln", 0.20),
            ("start_0", "full", "aln", None),
            ("start_0", "no_front", "aln", None),
            ("start_0", "body_iso", "aln", None),
            ("mid550_original", "full", "aln", None),
            ("mid550_original", "no_front", "aln", None),
            ("mid550_photos", "full", "aln", None),
            ("mid550_photos", "no_front", "aln", None),
            ("combined_original", "full", "raw", None),
            ("combined_original", "full", "aln", None),
            ("combined_original", "no_front", "aln", None),
            ("combined_photos", "full", "raw", None),
            ("combined_photos", "full", "aln", None),
            ("combined_photos", "no_front", "aln", None),
            ("combined_photos", "body_iso", "aln", None),
        ]

        for model_key, mode, pose_mode, op_ov in variants:
            m = models[model_key]
            zn = (m["means"] - c_t) @ n_t
            front_mask = non_body & (zn > 0.0005)
            no_front_mask = ~front_mask
            subset = body_idx if "body_iso" in mode else (no_front_mask if mode == "no_front" else None)

            for f in ALL_DEV:
                vc = view_cache[f]
                pose = vc["pose_raw"] if pose_mode == "raw" else vc["pose_aln"]
                ch = vc["ch_raw"] if pose_mode == "raw" else vc["ch_aln"]
                ref = vc["ref_raw"] if pose_mode == "raw" else vc["ref_aln"]
                p939 = vc["p939_raw"] if pose_mode == "raw" else vc["p939_aln"]
                bg_rgb = vc["bg_rgb"] if "body_iso" in mode else None

                crop_g, _ = render_crop(m, pose, vc["k"], ch, booth.size, subset=subset, bg_rgb=bg_rgb, op_override=op_ov)
                front_al = float("nan")
                body_w = float("nan")
                if mode == "full" and pose_mode == "aln":
                    _, al_f = render_crop(m, pose, vc["k"], ch, booth.size, subset=front_mask)
                    _, al_b = render_crop(m, pose, vc["k"], ch, booth.size, subset=body_idx)
                    front_al = float(al_f.mean())
                    body_w = float(((1.0 - al_f) * al_b).mean())

                pred = ocr(crop_g)
                c_val = cer(pred, answer)
                ex = int(pred == answer)
                p5, p95 = float(np.percentile(crop_g, 5)), float(np.percentile(crop_g, 95))
                rx = 24 if pose_mode == "raw" else 10
                ry = 11 if pose_mode == "raw" else 10
                c0_939, pk_939, dx_939, dy_939 = highpass_align(crop_g, p939, rx=rx, ry=ry)
                c0_ref, pk_ref, dx_ref, dy_ref = highpass_align(crop_g, ref, rx=rx, ry=ry)
                render_rows.append({
                    "seed": seed, "model": model_key, "mode": mode, "pose_mode": pose_mode,
                    "frame": f, "group": vc["group"],
                    "distance_m": round(vc["geom_aln"]["distance_m"], 3),
                    "azimuth_deg": round(vc["geom_aln"]["azimuth_deg"], 1),
                    "exact": ex, "cer": round(c_val, 4),
                    "contrast_p95_p5": round(p95 - p5, 1), "p5": round(p5, 1), "p95": round(p95, 1),
                    "psnr_vs_939": round(crop_psnr(crop_g, p939), 2),
                    "front_alpha": round(front_al, 4) if np.isfinite(front_al) else "",
                    "body_weight": round(body_w, 4) if np.isfinite(body_w) else "",
                    "vs939_c0": round(c0_939, 3), "vs939_pk": round(pk_939, 3), "vs939_dx": dx_939, "vs939_dy": dy_939,
                    "vsref_c0": round(c0_ref, 3), "vsref_pk": round(pk_ref, 3), "vsref_dx": dx_ref, "vsref_dy": dy_ref,
                    "ocr": pred,
                })
                if seed == 43 and pose_mode == "aln" and (
                    (model_key == "start_0" and mode in ("full", "body_iso"))
                    or (model_key == "mid550_photos" and mode == "full")
                    or (model_key == "combined_original" and mode == "full")
                    or (model_key == "combined_photos" and mode in ("full", "no_front", "body_iso"))
                ):
                    sheet_tiles[f].append((f"{model_key}_{mode}", crop_g))
                elif seed in (71, 101) and pose_mode == "aln" and model_key == "combined_photos" and mode == "full":
                    sheet_tiles[f].append((f"s{seed}_comb_p", crop_g))

    write_csv(OUTPUT_DIR / "projection_checks.csv", view_rows)
    write_csv(OUTPUT_DIR / "gaussian_renders.csv", render_rows)

    # Aggregate summary
    def _agg(rows_in: list[dict[str, object]], grp: str | None = None) -> dict[str, object]:
        sub = [r for r in rows_in if grp is None or r["group"] == grp]
        return {
            "n": len(sub),
            "exact": sum(int(r["exact"]) for r in sub),
            "mean_cer": round(float(np.mean([float(r["cer"]) for r in sub])), 4),
            "mean_contrast": round(float(np.mean([float(r["contrast_p95_p5"]) for r in sub])), 1),
            "mean_front_alpha": round(float(np.mean([float(r["front_alpha"]) for r in sub if r["front_alpha"] != ""])), 3) if any(r["front_alpha"] != "" for r in sub) else None,
            "mean_body_weight": round(float(np.mean([float(r["body_weight"]) for r in sub if r["body_weight"] != ""])), 3) if any(r["body_weight"] != "" for r in sub) else None,
            "mean_abs_dx_vs939": round(float(np.mean([abs(int(r["vs939_dx"])) for r in sub])), 2),
        }

    summary_rows: list[dict[str, object]] = []
    seen_keys = []
    for r in render_rows:
        k = (r["model"], r["mode"], r["pose_mode"])
        if k not in seen_keys:
            seen_keys.append(k)
    for model_key, mode, pose_mode in seen_keys:
        sub = [r for r in render_rows if r["model"] == model_key and r["mode"] == mode and r["pose_mode"] == pose_mode]
        for grp in ("baseline_4", "wider_12", "all_16"):
            st = _agg(sub, None if grp == "all_16" else grp)
            summary_rows.append({"model": model_key, "mode": mode, "pose_mode": pose_mode, "group": grp, **st})
    write_csv(OUTPUT_DIR / "summary.csv", summary_rows)

    # Build visual contact sheet across representative wide views + baseline 10008
    vis_frames = [10008, 3270, 3540, 684, 12000, 12042, 11724, 11682, 10446, 11412]
    col_blocks = []
    for f in vis_frames:
        rows_im = []
        for lbl, im in sheet_tiles[f]:
            tile = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            c_val = cer(ocr(im), answer)
            cv2.putText(tile, f"{f} {lbl} c={c_val:.2f}", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 220), 1, cv2.LINE_AA)
            rows_im.append(tile)
        col_blocks.append(np.vstack(rows_im))
    top_strip = np.hstack(col_blocks[:5])
    bot_strip = np.hstack(col_blocks[5:])
    sheet_path = OUTPUT_DIR / "contact_sheet.png"
    cv2.imwrite(str(sheet_path), np.vstack([top_strip, np.full((8, top_strip.shape[1], 3), 255, dtype=np.uint8), bot_strip]))

    p939_base = sum(int(r["p939_aln_exact"]) for r in view_rows if r["group"] == "baseline_4")
    p939_wide = sum(int(r["p939_aln_exact"]) for r in view_rows if r["group"] == "wider_12")
    p939_raw_wide = sum(int(r["p939_raw_exact"]) for r in view_rows if r["group"] == "wider_12")
    ref_raw_wide = sum(int(r["ref_raw_exact"]) for r in view_rows if r["group"] == "wider_12")
    ref_aln_wide = sum(int(r["ref_aln_exact"]) for r in view_rows if r["group"] == "wider_12")

    dev_spec = {
        "wall_weight": wall_weight,
        "wall_gate_passes": bool(wall_gate.get("passes", False)),
        "room_pass_seeds": combined_decision["room_pass_seeds"],
        "heldout_right_body_exact_seeds": combined_decision["exacts_gain_seeds"],
        "stage5_gate_met": combined_decision["stage5_gate_met"],
        "baseline_4_frames": list(BASELINE_DEV),
        "wider_12_frames": list(WIDER_DEV),
        "all_16_frames": list(ALL_DEV),
        "disjoint_from_holdout_verified": True,
        "holdout_size": len(holdout),
        "frame_939_direct_projection": {
            "baseline_4_aln_exact": f"{p939_base}/4",
            "wider_12_aln_exact": f"{p939_wide}/12",
            "wider_12_raw_exact": f"{p939_raw_wide}/12",
            "ref_raw_wider_12_exact": f"{ref_raw_wide}/12",
            "ref_aln_wider_12_exact": f"{ref_aln_wide}/12",
        },
        "source_artifacts": {
            "combined_decision": str(LATE_REPLAY_DIR / "combined/decision.json"),
            "combined_gate": str(LATE_REPLAY_DIR / "combined/development_gate.json"),
            "combined_receipt": str(LATE_REPLAY_DIR / "combined/development_receipt.json"),
            "wall_gate": str(LATE_REPLAY_DIR / "wall_0.25/development_gate.json"),
            "protected_protocol": str(LATE_REPLAY_DIR / "combined/protected_protocol.json"),
        },
    }
    write_json(OUTPUT_DIR / "development_views.json", dev_spec)

    verif = {
        "inputs_sha256": {
            "selection": sha256_file(SELECTION_PATH),
            "combined_decision": sha256_file(LATE_REPLAY_DIR / "combined/decision.json"),
            "combined_gate": sha256_file(LATE_REPLAY_DIR / "combined/development_gate.json"),
            "combined_receipt": sha256_file(LATE_REPLAY_DIR / "combined/development_receipt.json"),
            "wall_025_gate": sha256_file(LATE_REPLAY_DIR / "wall_0.25/development_gate.json"),
            "protected_protocol": sha256_file(LATE_REPLAY_DIR / "combined/protected_protocol.json"),
            **checked_ckpts,
        },
        "outputs_sha256": {
            "development_views": sha256_file(OUTPUT_DIR / "development_views.json"),
            "projection_checks": sha256_file(OUTPUT_DIR / "projection_checks.csv"),
            "gaussian_renders": sha256_file(OUTPUT_DIR / "gaussian_renders.csv"),
            "summary": sha256_file(OUTPUT_DIR / "summary.csv"),
            "contact_sheet": sha256_file(sheet_path),
        },
    }
    write_json(OUTPUT_DIR / "verification.json", verif)
    print(f"Wider dev evaluation complete -> {OUTPUT_DIR}")
    print(f"939 aligned exact: baseline={p939_base}/4, wider={p939_wide}/12 | raw wider ref={ref_raw_wide}/12 -> aln ref={ref_aln_wide}/12")
    for s in summary_rows:
        if s["group"] == "wider_12":
            print(f"wider_12 | {s['model']:17s} {s['mode']:14s} {s['pose_mode']:3s} | exact={s['exact']:2d}/{s['n']:2d} cer={s['mean_cer']:.3f} ctr={s['mean_contrast']:5.1f} front={s['mean_front_alpha']} bw={s['mean_body_weight']} |dx|={s['mean_abs_dx_vs939']}")


if __name__ == "__main__":
    main()
