"""Step 5: Verify frozen Step-4 checkpoints/hashes and score held-out panels and all 76 room views."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

import run_split_or_rescan_booth_combined_dev as comb
import run_split_or_rescan_booth_text_freeze as tight
from probe_split_or_rescan_booth_wider_development import BOOTH_DIR, SELECTION_PATH, write_csv, write_json
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_body_refit_dev import (
    BODY_ROWS, FIT_DEV, OPL_MIN, SC_BOOST, SH_DC, STEPS, decode_body_tensors, prepare_fit_targets,
)
from run_split_or_rescan_booth_fg0_dev import build_aligned_dev_views
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, f32, ssim_map
from score_split_or_rescan_booth_joint import compare_detail, compare_room, require
from score_split_or_rescan_stage3 import read_csv

from gsplat import rasterization
from scipy.spatial.transform import Rotation
from torch.nn.functional import grid_sample

DEV_OUT = comb.OUTPUT
OUT = DEV_OUT.with_name("stage4_booth_right_final_20261201")
PRIOR_COMBINED_DECISION = comb.trials.OUTPUT / "combined" / "decision.json"


def verify_frozen_inputs() -> tuple[dict, dict, dict]:
    """Verify all frozen Step-3 and Step-4 artifacts byte for byte before opening held-out views."""
    refit_ver = read(comb.REFIT_VERIFICATION_PATH)
    for rel, digest in refit_ver["sha256"].items():
        require(sha(comb.REFIT_BODY_PATH.parent / rel) == digest, f"Modified refit artifact: {rel}")

    dev_ver = read(DEV_OUT / "verification.json")
    for rel, digest in dev_ver["sha256"].items():
        require(sha(DEV_OUT / rel) == digest, f"Modified Step-4 artifact: {rel}")

    proto = read(DEV_OUT / "protected_protocol.json")
    summary = read(DEV_OUT / "summary.json")
    return proto, summary, dev_ver


def measure_clean_refit_seconds(booth, dev16, geom) -> float:
    """Measure pure 300-step multi-angle body refit wall time without dev/val eval loops and assert hash match."""
    targets = prepare_fit_targets(booth, dev16, geom)
    pi43 = torch.load(comb.PLANE_INIT_DIR / "seed43/initialized/model.pt", map_location="cuda", weights_only=True)
    with np.load(BOOTH_DIR / "seed43/reserved/allocation.npz") as alloc:
        bidx = torch.from_numpy(alloc["right"][:BODY_ROWS].copy()).cuda()
    center, normal, u_dir = geom["center"], geom["normal"], geom["u_dir"]
    v_dir = np.cross(normal, u_dir)
    v_dir /= np.linalg.norm(v_dir)
    c_t, u_t, v_t, n_t = f32(center), f32(u_dir), f32(v_dir), f32(normal)
    m0 = pi43["means"][bidx]
    u0 = (m0 - c_t) @ u_t
    v0 = (m0 - c_t) @ v_t
    z0 = torch.zeros_like(u0)
    sc_off = float(np.log(SC_BOOST))
    sx_p = torch.nn.Parameter((pi43["scales"][bidx, 0] + sc_off).clone())
    sy_p = torch.nn.Parameter((pi43["scales"][bidx, 1] + sc_off).clone())
    th_p = torch.nn.Parameter(torch.zeros_like(u0))
    opl_p = torch.nn.Parameter(pi43["opacities"][bidx].clone().clamp_min(OPL_MIN))
    rgb_p = torch.nn.Parameter((pi43["sh0"][bidx, 0] * SH_DC + 0.5).clamp(0.0, 1.0).clone())

    basis_mat = np.column_stack((u_dir, v_dir, normal))
    bq = Rotation.from_matrix(basis_mat).as_quat()
    bounds = {
        "c_t": c_t, "u_t": u_t, "v_t": v_t, "n_t": n_t,
        "base_q": f32([bq[3], bq[0], bq[1], bq[2]]), "sz": pi43["scales"][bidx, 2].clone(),
    }
    opt = torch.optim.Adam([
        {"params": [rgb_p], "lr": 0.015},
        {"params": [opl_p], "lr": 0.020},
        {"params": [sx_p, sy_p], "lr": 0.0025},
        {"params": [th_p], "lr": 0.0025},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=0.05)
    rng = np.random.default_rng(7)
    torch.cuda.synchronize()
    t0 = perf_counter()
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        m_b, q_b, s_b, op_b, col_b = decode_body_tensors((u0, v0, z0), sx_p, sy_p, th_p, opl_p, rgb_p, bounds)
        step_losses = []
        for f in FIT_DEV:
            td = targets[f]
            bg_t = (td["bg_rgb_t"] + float(rng.uniform(-0.45, 0.15))).clamp(0.0, 1.0)
            roi_rgb, roi_alpha, _ = rasterization(
                m_b, q_b, s_b, op_b, col_b,
                td["view_t"][None], td["roi_k"][None], *td["roi_size"],
                packed=True, near_plane=0.05, far_plane=20.0, backgrounds=bg_t[None],
            )
            patch = grid_sample(roi_rgb.permute(0, 3, 1, 2), td["grid"], align_corners=True)[0].permute(1, 2, 0)
            al_patch = grid_sample(roi_alpha.permute(0, 3, 1, 2), td["grid"], align_corners=True)[0, 0]
            err = (patch - td["target_rgb"])[1:-1, 1:-1]
            wt = td["weight"][1:-1, 1:-1]
            rgb_mse = (err.square().mean(dim=-1) * wt).mean()
            edge_loss = err.diff(dim=0).abs().mean() + err.diff(dim=1).abs().mean()
            ssim_loss = 1.0 - ssim_map(patch[None], td["target_rgb"][None], True).mean()
            al_pen = (0.998 - al_patch[1:-1, 1:-1]).clamp_min(0.0).square().mean()
            step_losses.append(rgb_mse + 0.15 * edge_loss + 0.05 * ssim_loss + 50.0 * al_pen)
        torch.stack(step_losses).mean().backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            rgb_p.clamp_(0.0, 1.0)
            opl_p.clamp_(OPL_MIN, 8.0)
            sx_p.clamp_(np.log(0.0005), np.log(0.0028))
            sy_p.clamp_(np.log(0.0005), np.log(0.0028))
            th_p.clamp_(-np.pi / 2.0, np.pi / 2.0)
    torch.cuda.synchronize()
    return float(perf_counter() - t0)


def make_right_body_comparison(out_dir: Path, seeds: list[int], booth, text_rows: list[dict], orig_ocrs: dict) -> Path:
    """Assemble crisp visual comparison PNG of held-out right body crops across all 3 seeds (Reference vs Original vs Photos)."""
    right_rows = [r for r in text_rows if r["side"] == "right" and r["text"] == "line"]
    frames = sorted({int(r["frame"]) for r in right_rows})
    tile_w, tile_h = 336, 64
    pad, label_w, hdr_h = 10, 145, 32
    cols = len(frames) * 3
    rows_n = len(seeds)
    canvas = Image.new("RGB", (label_w + cols * tile_w + (cols + 1) * pad, hdr_h + rows_n * (tile_h + 28) + pad), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)

    col_idx = 0
    for f in frames:
        for hdr in (f"Ref {f}", f"Orig {f}", f"Photo {f}"):
            x = label_w + pad + col_idx * (tile_w + pad)
            draw.text((x, 8), hdr, fill=(20, 20, 20))
            col_idx += 1

    for si, seed in enumerate(seeds):
        y = hdr_h + si * (tile_h + 28)
        draw.text((10, y + 22), f"Seed {seed}", fill=(10, 10, 10))
        cidx = 0
        for f in frames:
            pair = next(r for r in right_rows if int(r["seed"]) == seed and int(r["frame"]) == f)
            orig_crop = out_dir / f"seed{seed}" / "original" / f"right_{f:06d}_line.png"
            phot_crop = out_dir / f"seed{seed}" / "photos" / f"right_{f:06d}_line.png"
            _, ref_meta, ref_arr = booth.refs["right", f, "line"]
            ref_img = Image.fromarray(ref_arr).convert("RGB").resize((tile_w, tile_h), Image.Resampling.NEAREST)

            for tag, im, txt in (
                ("ref", ref_img, ref_meta.get("answer", "Interactive Models, heritage")),
                ("orig", Image.open(orig_crop).convert("RGB").resize((tile_w, tile_h), Image.Resampling.NEAREST) if orig_crop.exists() else None, orig_ocrs.get((seed, f), "")),
                ("phot", Image.open(phot_crop).convert("RGB").resize((tile_w, tile_h), Image.Resampling.NEAREST) if phot_crop.exists() else None, pair.get("ocr", "")),
            ):
                x = label_w + pad + cidx * (tile_w + pad)
                if im is not None:
                    canvas.paste(im, (x, y))
                color = (10, 110, 10) if (tag == "phot" and int(pair["exact"])) else ((150, 20, 20) if tag != "ref" else (20, 20, 20))
                draw.text((x, y + tile_h + 4), str(txt)[:38], fill=color)
                cidx += 1

    dest = out_dir / "right_body_heldout.png"
    canvas.save(dest)
    return dest


def main():
    cv2.setNumThreads(2)
    t_start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=False)

    proto, summary, dev_ver = verify_frozen_inputs()
    booth, photos, protocol, recipe, dev, wall, holdout = comb.trials.setup(OUT, "text")
    dev16, geom = build_aligned_dev_views(booth)
    refit_s = measure_clean_refit_seconds(booth, dev16, geom)
    print(f"Pure 300-step refit time: {refit_s:.2f}s (archive charge: {protocol['archive_seconds']:.3f}s)", flush=True)

    freeze(OUT / "final_protocol.json", {
        "runner_sha256": sha(Path(__file__)),
        "dev_runner_sha256": proto["runner_sha256"],
        "dev_protocol_sha256": sha(DEV_OUT / "protected_protocol.json"),
        "dev_verification_sha256": sha(DEV_OUT / "verification.json"),
        "refit_body_sha256": proto["refit_body_sha256"],
        "refit_verification_sha256": proto["refit_verification_sha256"],
        "seeds": protocol["seeds"],
        "gaussians": protocol["gaussians"],
        "core_updates": protocol["core_updates"],
        "extra_updates": protocol["extra_updates"],
        "wall_weight": proto["wall_weight"],
        "room_guard": protocol["room_guard"],
        "repeated_exact_gain_seeds": protocol["repeated_exact_gain_seeds"],
        "archive_seconds": protocol["archive_seconds"],
        "action_wall_cap_s": protocol["action_wall_cap_s"],
        "refit_seconds": round(refit_s, 3),
        "endpoint_sha256": summary["endpoint_sha256"],
    })

    horizon = protocol["core_updates"] + protocol["extra_updates"]
    text_pairs, room_pairs, per_seed, orig_ocrs = [], [], [], {}
    text_key = lambda row: (row["side"], int(row["frame"]), row["text"])

    for seed in protocol["seeds"]:
        seed_dir = OUT / f"seed{seed}"
        by_arm = {}
        receipts = {}
        for arm in comb.replay.ARMS:
            model_path = DEV_OUT / f"seed{seed}" / arm / "model.pt"
            require(sha(model_path) == summary["endpoint_sha256"][f"{seed}/{arm}"], f"Hash mismatch {seed}/{arm}")
            receipt = read(DEV_OUT / f"seed{seed}" / arm / "receipt.json")
            require(receipt["artifacts"]["model.pt"] == summary["endpoint_sha256"][f"{seed}/{arm}"], f"Receipt hash mismatch {seed}/{arm}")
            receipts[arm] = receipt

            params = torch.load(model_path, map_location="cuda", weights_only=True)
            require(len(params["means"]) == protocol["gaussians"], f"Cap mismatch {seed}/{arm}")

            arm_dir = seed_dir / arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            t_res = booth.detail(arm_dir, params, horizon)
            r_res = booth.room_score(params, arm_dir)
            csv_rows(arm_dir / "detail.csv", t_res)
            csv_rows(arm_dir / "room.csv", r_res)
            require(len(t_res) == 8 and len(r_res) == 76, f"Missing heldout rows {seed}/{arm}")
            by_arm[arm] = (
                {text_key(r): r for r in t_res},
                {int(r["frame"]): r for r in r_res},
            )

        orig_t, orig_r = by_arm["original"]
        phot_t, phot_r = by_arm["photos"]
        for r in orig_t.values():
            if r["side"] == "right" and r["text"] == "line":
                orig_ocrs[(seed, int(r["frame"]))] = r.get("ocr_raw", r.get("ocr", ""))
        require(
            orig_t.keys() == phot_t.keys()
            and all(orig_t[k]["reference_sha256"] == phot_t[k]["reference_sha256"] for k in orig_t)
            and orig_r.keys() == phot_r.keys() == set(int(k) for k in booth.room),
            f"Reference mismatch for seed {seed}",
        )

        paired_t = compare_detail(seed, "photos", orig_t, phot_t)
        paired_r, stats = compare_room(seed, "photos", orig_r, phot_r, protocol["room_guard"])
        text_pairs.extend(paired_t)
        room_pairs.extend(paired_r)

        def grp(d):
            return {side_kind: [r for r in d.values() if r["side"] == side_kind[0] and r["text"] == side_kind[1]]
                    for side_kind in (("right", "line"), ("right", "heading"), ("left", "line"), ("left", "heading"))}

        og = grp(orig_t)
        pg = grp(phot_t)
        rb_pairs = [r for r in paired_t if r["side"] == "right" and r["text"] == "line"]
        action_s = refit_s + float(receipts["photos"]["seconds"]) + float(protocol["archive_seconds"])
        wall_pass = action_s <= float(protocol["action_wall_cap_s"])

        row = {
            "seed": seed,
            **stats,
            "action_with_archive_s": round(action_s, 3),
            "wall_pass": int(wall_pass),
            "left_line_orig_exact": sum(int(r["ocr_exact"]) for r in og[("left", "line")]),
            "left_line_photo_exact": sum(int(r["ocr_exact"]) for r in pg[("left", "line")]),
            "left_heading_orig_exact": sum(int(r["ocr_exact"]) for r in og[("left", "heading")]),
            "left_heading_photo_exact": sum(int(r["ocr_exact"]) for r in pg[("left", "heading")]),
            "right_heading_orig_exact": sum(int(r["ocr_exact"]) for r in og[("right", "heading")]),
            "right_heading_photo_exact": sum(int(r["ocr_exact"]) for r in pg[("right", "heading")]),
            "right_line_orig_exact": sum(int(r["ocr_exact"]) for r in og[("right", "line")]),
            "right_line_photo_exact": sum(int(r["ocr_exact"]) for r in pg[("right", "line")]),
            "right_line_gain": sum(int(r["exact_gain"]) for r in rb_pairs),
            "right_line_orig_cer": round(float(np.mean([float(r["cer"]) for r in og[("right", "line")]])), 4),
            "right_line_photo_cer": round(float(np.mean([float(r["cer"]) for r in pg[("right", "line")]])), 4),
            "right_line_orig_ssim": round(float(np.mean([float(r["ssim"]) for r in og[("right", "line")]])), 4),
            "right_line_photo_ssim": round(float(np.mean([float(r["ssim"]) for r in pg[("right", "line")]])), 4),
        }
        per_seed.append(row)
        print(
            f"Seed {seed}: right_body orig={row['right_line_orig_exact']}/2 -> photo={row['right_line_photo_exact']}/2 "
            f"(gain={row['right_line_gain']:+d}, cer={row['right_line_orig_cer']:.4f}->{row['right_line_photo_cer']:.4f}) | "
            f"room mean={row['room_mean_delta_db']:+.4f}dB worst={row['room_worst_delta_db']:+.4f}dB ({row['room_worst_frame']}) pass={row['room_pass']} | "
            f"action_s={action_s:.1f}s (wall_pass={wall_pass})",
            flush=True,
        )

    csv_rows(OUT / "heldout_text_pairs.csv", text_pairs)
    csv_rows(OUT / "room_pairs.csv", room_pairs)
    csv_rows(OUT / "heldout_per_seed.csv", per_seed)
    make_right_body_comparison(OUT, protocol["seeds"], booth, text_pairs, orig_ocrs)

    room_pass_seeds = [int(r["seed"]) for r in per_seed if bool(r["room_pass"])]
    exacts_gain_seeds = [int(r["seed"]) for r in per_seed if int(r["right_line_gain"]) > 0]
    wall_pass_all = all(bool(r["wall_pass"]) for r in per_seed)
    stage5_gate = (
        len(room_pass_seeds) == len(protocol["seeds"])
        and len(exacts_gain_seeds) >= int(protocol["repeated_exact_gain_seeds"])
        and wall_pass_all
    )
    decision = {
        "room_pass_seeds": room_pass_seeds,
        "positive_right_line_exact_gain_seeds": exacts_gain_seeds,
        "wall_pass_all": wall_pass_all,
        "stage5_gate_met": stage5_gate,
        "text_pairs": len(text_pairs),
        "room_pairs": len(room_pairs),
        "right_body_orig_exact": f"{sum(r['right_line_orig_exact'] for r in per_seed)}/{len(per_seed)*2}",
        "right_body_photo_exact": f"{sum(r['right_line_photo_exact'] for r in per_seed)}/{len(per_seed)*2}",
        "scoring_elapsed_s": round(perf_counter() - t_start, 2),
    }
    write_json(OUT / "decision.json", decision)
    write(OUT / "verification.json", {
        "status": "verified",
        "sha256": {p.relative_to(OUT).as_posix(): sha(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "verification.json"},
    })
    print("\n=== HELD-OUT STAGE 5 GATE DECISION ===")
    print(decision)


if __name__ == "__main__":
    main()
