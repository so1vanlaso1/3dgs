"""Test Stage 4 booth foreground protection from update 0 across both arms on aligned dev views."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import run_split_or_rescan_booth_late_lock as late_lock
from audit_split_or_rescan_stage4_archive import held_out_flow
from prepare_split_or_rescan_booth_joint import TARGETS, native as to_native
from probe_split_or_rescan_booth_wider_development import (
    ALL_DEV, BASELINE_DEV, WIDER_DEV, highpass_align, pose_geometry_metrics, render_crop,
)
from register_split_or_rescan_stage2 import project, read, sha, transform, write
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, load_png, render
from score_split_or_rescan_booth_joint import require
from score_split_or_rescan_booth_projection import geometry, warp_crop
from score_split_or_rescan_stage2 import cer, ocr
from score_split_or_rescan_stage3 import read_csv
from screen_split_or_rescan_booth_right import DIMENSIONS, rectify


trials = late_lock.trials
previous = trials.previous
protected = trials.protected
replay = trials.replay

OUTPUT = trials.OUTPUT.with_name("stage4_booth_right_fg0_dev_20261201")
WALL_WEIGHT = 0.25
SLAB_UV_PAD_M = 0.10
SLAB_Z_MIN_M = -0.003
SLAB_Z_MAX_M = 0.250
OVERLAP_Z_MIN_M = -0.002


def build_aligned_dev_views(booth):
    """Prepare the 16 disjoint aligned right-line dev cameras + frame-939 targets (zero holdout)."""
    quad = booth.regions["right"]["line"]
    center = quad.mean(axis=0)
    basis = np.linalg.svd(quad - center, full_matrices=False)[2]
    normal = basis[2]
    a_id = booth.setup["right"]["anchor"]
    a_pose, a_k = protected.capture_camera(booth.cameras, a_id)
    a_cam = -a_pose[:, :3].T @ a_pose[:, 3]
    if normal @ (a_cam - center) < 0:
        normal = -normal
    plane = (center, basis[:2].T, normal)
    u_vec = quad[1] - quad[0]
    w_len = float(np.linalg.norm(u_vec))
    u_dir = u_vec / w_len
    v_vec = quad[3] - quad[0]
    h_len = float(np.linalg.norm(v_vec))
    v_dir = np.cross(normal, u_dir)

    panel_pts = np.asarray(list(booth.setup["right"]["quads_world"].values())).reshape(-1, 3)
    p_center = panel_pts.mean(axis=0)
    p_normal = np.linalg.svd(panel_pts - p_center, full_matrices=False)[2][2]
    if p_normal @ (a_cam - p_center) < 0:
        p_normal = -p_normal

    a_gray = cv2.cvtColor(booth.images[a_id].cpu().numpy(), cv2.COLOR_RGB2GRAY)
    cfg = TARGETS["right"]
    flow_region = to_native([[440, 196], [629, 197], [613, 581], [430, 596]])
    a_line, a_heading = to_native(cfg["line"]), to_native(cfg["heading"])

    source = booth.setup["right"]["cameras"]["targeted"]["939"]
    src_gray = load_png(source["image"], source["rgb_sha256"], cv2.IMREAD_GRAYSCALE)

    w, h = DIMENSIONS["line"]
    views = {}
    for f in ALL_DEV:
        pose_raw, k = protected.capture_camera(booth.cameras, f)
        gray = cv2.cvtColor(booth.images[f].cpu().numpy(), cv2.COLOR_RGB2GRAY)
        pose_aln = pose_raw
        if f not in BASELINE_DEV:
            flow = held_out_flow(
                a_gray, flow_region, a_line, a_heading, gray, k, pose_raw,
                p_center, p_normal, a_pose, a_k, reserve_near=True, near_pad=28, fit_band=195,
            )
            require(flow is not None, f"held_out_flow failed on dev frame {f}")
            pose_aln = flow[0]
        uv, _ = project(quad, pose_aln, k)
        _, ch = rectify(gray, uv, "line")
        qd = transform(np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]), np.linalg.inv(ch)).astype(np.float32)
        h939, tuv939, _, _ = geometry(source, {"pose": pose_aln, "k_opencv": k}, *plane, ch, DIMENSIONS["line"], booth.size)
        p939, sup = warp_crop(src_gray, h939, ch, DIMENSIONS["line"], tuv939, native=True)
        require(bool(sup.all()), f"Incomplete 939 projection on dev frame {f}")
        view_t = torch.eye(4, device="cuda", dtype=torch.float32)
        view_t[:3, :] = torch.from_numpy(pose_aln).float().cuda()
        k_t = torch.from_numpy(k).float().cuda()
        k_t[:2, 2] += 0.5
        geom = pose_geometry_metrics(pose_aln, center, u_dir, v_dir, normal)
        views[f] = {
            "group": "baseline_4" if f in BASELINE_DEV else "wider_12",
            "pose": pose_aln, "k": k, "crop_h": ch, "quad2d": qd,
            "view_t": view_t, "k_t": k_t, "p939": p939, "geom": geom,
        }
    frame_geom = {"center": center, "normal": normal, "u_dir": u_dir, "v_dir": v_dir, "w_len": w_len, "h_len": h_len}
    return views, frame_geom


@torch.no_grad()
def select_fg0_rows(start_path, right, prior_region_rows, dev16, frame_geom, booth_size, extra_rows=None):
    """Select non-body foreground/near-plane (and optional prior local) rows at step 0."""
    body = right[:protected.BODY_ROWS]
    start_m = torch.load(start_path, map_location="cuda", weights_only=True)["params"]
    means = start_m["means"]
    c_t = torch.from_numpy(frame_geom["center"]).cuda().float()
    n_t = torch.from_numpy(frame_geom["normal"]).cuda().float()
    u_t = torch.from_numpy(frame_geom["u_dir"]).cuda().float()
    v_t = torch.from_numpy(frame_geom["v_dir"]).cuda().float()
    zn = (means - c_t) @ n_t
    un = (means - c_t) @ u_t
    vn = (means - c_t) @ v_t

    non_right = torch.ones(len(means), dtype=torch.bool, device="cuda")
    non_right[right] = False
    non_body = torch.ones(len(means), dtype=torch.bool, device="cuda")
    non_body[body] = False

    ov_ids = set()
    for f, vc in dev16.items():
        _, _, meta = render(start_m, vc["view_t"], vc["k_t"], booth_size)
        xy = meta["means2d"].cpu().numpy()
        rad = meta["radii"].cpu().numpy() + 1
        gids = meta["gaussian_ids"].cpu().numpy()
        qd = vc["quad2d"]
        low, high = qd.min(0), qd.max(0)
        cand = np.flatnonzero(((xy + rad >= low) & (xy - rad <= high)).all(1))
        for i in cand:
            gid = int(gids[i])
            if not non_right[gid] or float(zn[gid]) < OVERLAP_Z_MIN_M:
                continue
            x0, y0 = xy[i] - rad[i]
            x1, y1 = xy[i] + rad[i]
            if cv2.intersectConvexConvex(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), qd)[0] > 0:
                ov_ids.add(gid)

    slab_mask = (
        non_right
        & (zn >= SLAB_Z_MIN_M)
        & (zn <= SLAB_Z_MAX_M)
        & (un.abs() <= frame_geom["w_len"] / 2.0 + SLAB_UV_PAD_M)
        & (vn.abs() <= frame_geom["h_len"] / 2.0 + SLAB_UV_PAD_M)
    )
    slab_ids = set(slab_mask.nonzero().flatten().tolist())
    prior_ids = set(int(x) for x in prior_region_rows.tolist() if non_right[int(x)].item())
    extra_ids = set(int(x) for x in (extra_rows or []) if non_body[int(x)].item())
    selected = sorted(ov_ids | slab_ids | prior_ids | extra_ids)
    require(len(selected) > 0 and set(selected).isdisjoint(set(body.tolist())), "Invalid fg0 row selection")
    return selected, {
        "overlap_z_ge_neg2mm": len(ov_ids),
        "panel_front_slab": len(slab_ids),
        "prior_region_rows": len(prior_ids),
        "extra_local_rows": len(extra_ids),
        "total_fg0_rows": len(selected),
    }


@torch.no_grad()
def evaluate_dev16(model, body_idx, dev16, frame_geom, booth_size, answer):
    """Evaluate aligned full and no_front crops plus front_alpha across all 16 dev views."""
    c_t = torch.from_numpy(frame_geom["center"]).cuda().float()
    n_t = torch.from_numpy(frame_geom["normal"]).cuda().float()
    non_body = torch.ones(len(model["means"]), dtype=torch.bool, device="cuda")
    non_body[body_idx] = False
    zn = (model["means"] - c_t) @ n_t
    front_mask = non_body & (zn > 0.0005)
    no_front_mask = ~front_mask

    rows = []
    for f, vc in dev16.items():
        pose, k, ch, p939 = vc["pose"], vc["k"], vc["crop_h"], vc["p939"]
        full_g, _ = render_crop(model, pose, k, ch, booth_size)
        nof_g, _ = render_crop(model, pose, k, ch, booth_size, subset=no_front_mask)
        _, al_f = render_crop(model, pose, k, ch, booth_size, subset=front_mask)
        _, al_b = render_crop(model, pose, k, ch, booth_size, subset=body_idx)
        pred_full = ocr(full_g)
        pred_nof = ocr(nof_g)
        p5, p95 = float(np.percentile(full_g, 5)), float(np.percentile(full_g, 95))
        _, _, dx, dy = highpass_align(full_g, p939, rx=10, ry=10)
        rows.append({
            "frame": f, "group": vc["group"],
            "full_exact": int(pred_full == answer), "full_cer": round(cer(pred_full, answer), 4),
            "nof_exact": int(pred_nof == answer), "nof_cer": round(cer(pred_nof, answer), 4),
            "contrast_p95_p5": round(p95 - p5, 1),
            "front_alpha": round(float(al_f.mean()), 4),
            "body_weight": round(float(((1.0 - al_f) * al_b).mean()), 4),
            "dx_vs939": dx, "dy_vs939": dy, "full_ocr": pred_full,
        })
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--include-local", action="store_true", help="Also lock prior combined surrounding_rows from update 0.")
    args = parser.parse_args()
    out = OUTPUT.with_name("stage4_booth_right_fg0_local_dev_20261201") if args.include_local else OUTPUT
    cv2.setNumThreads(2)
    out.mkdir(parents=True, exist_ok=True)
    booth, photos, protocol, recipe, dev, wall, holdout = trials.setup(out, "text")
    wall_recipe = read(previous.OUTPUT / "wall" / "protected_protocol.json")
    prior_comb = read(trials.OUTPUT / "combined" / "protected_protocol.json") if args.include_local else None
    dev16, frame_geom = build_aligned_dev_views(booth)
    answer = booth.setup["right"]["answer"]

    fg0_by_seed, fg0_stats, archives = {}, {}, {}
    for seed in protocol["seeds"]:
        start, schedule, right, prior_region, _ = trials.inputs(seed, recipe, holdout)
        extra = prior_comb["surrounding_rows"][str(seed)] if args.include_local else None
        fg0_list, stats = select_fg0_rows(start, right, prior_region, dev16, frame_geom, booth.size, extra_rows=extra)
        fg0_by_seed[str(seed)] = fg0_list
        fg0_stats[str(seed)] = stats
        frames = wall_recipe["inputs"][str(seed)]["weighted_shared_frames"]
        archives[seed] = (start, schedule, right, frames)
        print(f"Seed {seed} fg0 rows (include_local={args.include_local}): {stats}", flush=True)

    freeze(out / "protected_protocol.json", {
        "runner_sha256": sha(Path(__file__)),
        "include_local": args.include_local,
        "prior_recipe": recipe,
        "activation_update": 0,
        "wall_weight": WALL_WEIGHT,
        "fg0_stats": fg0_stats,
        "fg0_rows": fg0_by_seed,
        "dev16_frames": list(ALL_DEV),
        "heldout_untouched": True,
    })

    summaries, dev16_rows, wall_cmp_rows, hashes = [], [], [], {}
    for seed, (start, schedule, right, frames) in archives.items():
        masks = previous.masks(booth, frames)
        fg0_tensor = torch.tensor(fg0_by_seed[str(seed)], dtype=torch.long, device="cuda")
        body = right[:protected.BODY_ROWS]
        core_orders, weighted_orders = [], []
        anchor = torch.load(start, map_location="cpu", weights_only=True)["params"]
        for arm in replay.ARMS:
            folder = out / f"seed{seed}" / arm
            with patch.object(previous, "WALL_WEIGHT", WALL_WEIGHT):
                previous.run(
                    folder, seed, arm, "combined", start, schedule, booth, photos, protocol,
                    right, fg0_tensor, dev, wall, masks, recipe["bounds_8bit"],
                )
            core_orders.append(protected.verify_training(seed, arm, folder, start, schedule, protocol, body.cpu()))
            events = read_csv(trials.verified(folder, "updates.csv"))
            weighted_orders.append(trials.timeline([r for r in events if r["wall_emphasized"] == "1"]))

            endpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
            require(
                all(replay.tight.bit_equal(endpoint[k][fg0_tensor.cpu()], anchor[k][fg0_tensor.cpu()]) for k in endpoint),
                f"fg0 protected rows drifted in {seed}/{arm}",
            )
            hashes[f"{seed}/{arm}"] = sha(folder / "model.pt")
            summaries.extend(previous.summarize(folder, seed, arm))

            # Compare wall_trace against combined and unweighted baseline
            comb_wall = {
                int(r["frame"]): r
                for r in read_csv(trials.OUTPUT / "combined" / f"seed{seed}" / arm / "wall_trace.csv")
                if r["count"] == "1100"
            }
            unw_wall = {
                int(r["frame"]): r
                for r in read_csv(trials.BASE / f"seed{seed}" / arm / "wall_trace.csv")
                if r["count"] == "1100"
            }
            new_wall = {int(r["frame"]): r for r in read_csv(folder / "wall_trace.csv") if r["count"] == "1100"}
            for f, nw in new_wall.items():
                cw, uw = comb_wall[f], unw_wall[f]
                wall_cmp_rows.append({
                    "seed": seed, "arm": arm, "frame": f,
                    "wall_db": float(nw["wall_psnr_db"]),
                    "delta_vs_unweighted_db": float(nw["wall_psnr_db"]) - float(uw["wall_psnr_db"]),
                    "delta_vs_combined_db": float(nw["wall_psnr_db"]) - float(cw["wall_psnr_db"]),
                    "off_panel_delta_vs_combined_db": float(nw["off_panel_psnr_db"]) - float(cw["off_panel_psnr_db"]),
                })

            model_gpu = torch.load(folder / "model.pt", map_location="cuda", weights_only=True)
            rows16 = evaluate_dev16(model_gpu, body, dev16, frame_geom, booth.size, answer)
            dev16_rows.extend({"seed": seed, "arm": arm, **r} for r in rows16)
            b4_ex = sum(r["full_exact"] for r in rows16 if r["group"] == "baseline_4")
            w12_ex = sum(r["full_exact"] for r in rows16 if r["group"] == "wider_12")
            w12_nof = sum(r["nof_exact"] for r in rows16 if r["group"] == "wider_12")
            w12_fa = float(np.mean([r["front_alpha"] for r in rows16 if r["group"] == "wider_12"]))
            w12_ctr = float(np.mean([r["contrast_p95_p5"] for r in rows16 if r["group"] == "wider_12"]))
            print(
                f"Seed {seed} {arm:8s} end1100: b4={b4_ex}/4, w12={w12_ex}/12 (nof={w12_nof}/12), "
                f"w12_front_alpha={w12_fa:.3f}, w12_contrast={w12_ctr:.1f}",
                flush=True,
            )
        require(core_orders[0] == core_orders[1] and len(core_orders[0]) == 1000 and weighted_orders[0] == weighted_orders[1],
                "Matched arm timeline mismatch")

    csv_rows(out / "development.csv", summaries)
    csv_rows(out / "dev16_evaluation.csv", dev16_rows)
    csv_rows(out / "wall_comparison.csv", wall_cmp_rows)

    agg = {}
    for arm in replay.ARMS:
        sub_b4 = [r for r in dev16_rows if r["arm"] == arm and r["group"] == "baseline_4"]
        sub_w12 = [r for r in dev16_rows if r["arm"] == arm and r["group"] == "wider_12"]
        sub_w = [r for r in wall_cmp_rows if r["arm"] == arm]
        agg[arm] = {
            "b4_exact": f"{sum(r['full_exact'] for r in sub_b4)}/{len(sub_b4)}",
            "w12_exact": f"{sum(r['full_exact'] for r in sub_w12)}/{len(sub_w12)}",
            "w12_nof_exact": f"{sum(r['nof_exact'] for r in sub_w12)}/{len(sub_w12)}",
            "all16_exact": f"{sum(r['full_exact'] for r in sub_b4 + sub_w12)}/{len(sub_b4) + len(sub_w12)}",
            "w12_mean_cer": round(float(np.mean([r["full_cer"] for r in sub_w12])), 4),
            "w12_mean_contrast": round(float(np.mean([r["contrast_p95_p5"] for r in sub_w12])), 1),
            "w12_mean_front_alpha": round(float(np.mean([r["front_alpha"] for r in sub_w12])), 3),
            "w12_mean_body_weight": round(float(np.mean([r["body_weight"] for r in sub_w12])), 3),
            "wall_delta_vs_unweighted_db": round(float(np.mean([r["delta_vs_unweighted_db"] for r in sub_w])), 4),
            "wall_delta_vs_combined_db": round(float(np.mean([r["delta_vs_combined_db"] for r in sub_w])), 4),
        }
    freeze(out / "summary.json", {"endpoint_sha256": hashes, "results_by_arm": agg})
    write(out / "verification.json", {
        "status": "verified",
        "sha256": {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name != "verification.json"},
    })
    print(f"\n=== Test 1 (fg0 include_local={args.include_local}) Summary ===")
    for arm, d in agg.items():
        print(f"  {arm:8s}: {d}")


if __name__ == "__main__":
    main()
