"""Step 4: Combine update-0 foreground/overlap lock (incl. ov_50mm & ov_sort) + Test-2 1,282-row body refit + wall_weight=0.25 and verify all dev gates across all 3 seeds."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch

import run_split_or_rescan_booth_fg0_dev as fg0_dev
import run_split_or_rescan_booth_text_freeze as tight
from probe_split_or_rescan_booth_wider_development import (
    ALL_DEV, BOOTH_DIR, PLANE_INIT_DIR, SELECTION_PATH, render_crop,
)
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_body_refit_dev import (
    BODY_ROWS, FIT_DEV, VAL_DEV, select_ov_sort_rows,
)
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, f32, render
from score_split_or_rescan_booth_joint import require
from score_split_or_rescan_stage2 import ocr
from score_split_or_rescan_stage3 import read_csv

trials = fg0_dev.trials
previous = fg0_dev.previous
protected = fg0_dev.protected
replay = fg0_dev.replay

OUTPUT = trials.OUTPUT.with_name("stage4_booth_right_combined_dev_20261201")
REFIT_BODY_PATH = Path("results/split_or_rescan/stage4_booth_right_body_refit_dev_20261201/fitted_body_1282.pt")
REFIT_VERIFICATION_PATH = REFIT_BODY_PATH.with_name("verification.json")
WALL_WEIGHT = 0.25
OV_Z_MIN_M = -0.050


@torch.no_grad()
def select_combined_fg0(start_pt: Path, right: torch.Tensor, prior_region: np.ndarray, prior_extra: list[int], dev16: dict, geom: dict, booth_size: tuple[int, int]):
    """Select ov_sort suppressions + non-right fg0 protection set strictly from warm + dev16 + quad plane geometry."""
    right_np = right.detach().cpu().numpy()
    raw = torch.load(start_pt, map_location="cuda", weights_only=True)
    pm = raw["params"]
    m_tmp = {k: v.clone() for k, v in pm.items()}
    c_t = f32(geom["center"])
    u_t = f32(geom["u_dir"])
    v_t = f32(geom["v_dir"])
    n_t = f32(geom["normal"])
    nx, ny = 65, 20
    gx, gy = np.meshgrid(((np.arange(nx) + 0.5) / nx - 0.5) * geom["w_len"], ((np.arange(ny) + 0.5) / ny - 0.5) * geom["h_len"])
    g_pts = c_t[None] + f32(gx.ravel())[:BODY_ROWS, None] * u_t[None] + f32(gy.ravel())[:BODY_ROWS, None] * v_t[None]
    m_tmp["means"][right[:BODY_ROWS].cuda()] = g_pts

    # 1) Minimal depth-sort / front crop occluders to zero out at step 0 in both arms
    ov_sort = select_ov_sort_rows(m_tmp, right_np, dev16, geom, booth_size)

    # 2) Non-right rows overlapping dev16 bbox with zn >= -50mm (prevents background veil drift behind/around line)
    zn = (pm["means"] - c_t) @ n_t
    non_right = torch.ones(len(pm["means"]), dtype=torch.bool, device="cuda")
    non_right[torch.from_numpy(right_np.copy()).cuda()] = False
    ov_50 = set()
    for _, vc in dev16.items():
        _, _, meta = render(pm, vc["view_t"], vc["k_t"], booth_size)
        xy = meta["means2d"].cpu().numpy()
        rad = meta["radii"].cpu().numpy()
        if rad.ndim == 2:
            rad = rad.max(axis=1)
        rad = rad + 2.0
        gids = meta["gaussian_ids"].cpu().numpy()
        qd = vc["quad2d"]
        low, high = qd.min(0), qd.max(0)
        for i in range(len(gids)):
            gid = int(gids[i])
            if not non_right[gid] or float(zn[gid]) < OV_Z_MIN_M:
                continue
            x, y, r = float(xy[i, 0]), float(xy[i, 1]), float(rad[i])
            if x + r < low[0] or x - r > high[0] or y + r < low[1] or y - r > high[1]:
                continue
            ov_50.add(gid)

    # 3) 3D panel-local backing/edge box (prevents neighbor drift around line corners) + prior slab/local rows
    un = (pm["means"] - c_t) @ u_t
    vn = (pm["means"] - c_t) @ v_t
    box_mask = non_right & (zn >= -0.045) & (zn <= 0.250) & (un.abs() <= 0.26) & (vn.abs() <= 0.14)
    box_rows = set(box_mask.nonzero().flatten().tolist())
    slab_rows, stats = fg0_dev.select_fg0_rows(start_pt, right_np, prior_region, dev16, geom, booth_size, extra_rows=prior_extra)
    merged = sorted(set(ov_sort) | ov_50 | box_rows | set(slab_rows))
    require(set(merged).isdisjoint(set(right_np.tolist())), "fg0 overlaps right reservation")
    stats.update({
        "ov_sort_suppressed": len(ov_sort),
        "ov_50mm_rows": len(ov_50),
        "panel_box_rows": len(box_rows),
        "total_fg0_rows": len(merged),
    })
    return ov_sort, merged, stats


def build_arm_starts(seed: int, warm_pt: Path, right: torch.Tensor, body_tensors: dict, ov_sort: list[int], fg0_rows: list[int], out_dir: Path):
    """Build matched orig_start and photo_start from warm reserved/state.pt."""
    raw = torch.load(warm_pt, map_location="cuda", weights_only=True)
    right_np = right.detach().cpu().numpy()
    bidx = right[:BODY_ROWS].cuda()
    hidx = right[BODY_ROWS:].cuda()
    ov_idx = torch.tensor(ov_sort, dtype=torch.long, device="cuda")

    def save_arm(with_photos: bool, path: Path):
        params = {k: v.clone() for k, v in raw["params"].items()}
        if len(ov_idx) > 0:
            params["opacities"][ov_idx] = float(np.log(1e-7 / (1.0 - 1e-7)))
        if with_photos:
            pi = torch.load(PLANE_INIT_DIR / f"seed{seed}/initialized/model.pt", map_location="cuda", weights_only=True)
            for k in ("means", "quats", "scales", "opacities", "sh0"):
                params[k][bidx] = body_tensors[k].cuda()
                params[k][hidx] = pi[k][hidx]
            params["shN"][right.cuda()] = 0.0
            reset_rows = sorted(set(right_np.tolist()) | set(fg0_rows))
        else:
            reset_rows = sorted(set(fg0_rows))

        opt_state = {}
        for name, state_dict in raw["optimizers"].items():
            sd = {**state_dict}
            if "state" in sd:
                new_st = {}
                for pid, pstate in sd["state"].items():
                    ps = {}
                    for mk, mv in pstate.items():
                        if mk in ("exp_avg", "exp_avg_sq") and isinstance(mv, torch.Tensor) and mv.shape[0] == len(params["means"]):
                            t = mv.clone()
                            t[reset_rows] = 0
                            ps[mk] = t
                        else:
                            ps[mk] = mv.clone() if isinstance(mv, torch.Tensor) else mv
                    new_st[pid] = ps
                sd["state"] = new_st
            opt_state[name] = sd
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**raw, "params": {k: v.cpu() for k, v in params.items()}, "optimizers": opt_state}, path)
        return path

    return save_arm(False, out_dir / "orig_start.pt"), save_arm(True, out_dir / "photo_start.pt")


def main():
    cv2.setNumThreads(2)
    t_start = perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    refit_ver = read(REFIT_VERIFICATION_PATH)
    require(sha(REFIT_BODY_PATH) == refit_ver["sha256"]["fitted_body_1282.pt"], "Refitted body hash mismatch")
    body_tensors = torch.load(REFIT_BODY_PATH, map_location="cuda", weights_only=True)

    booth, photos, protocol, recipe, dev, wall, holdout = trials.setup(OUTPUT, "text")
    wall_recipe = read(previous.OUTPUT / "wall" / "protected_protocol.json")
    prior_comb = read(trials.OUTPUT / "combined" / "protected_protocol.json")
    dev16, geom = fg0_dev.build_aligned_dev_views(booth)
    answer = booth.setup["right"]["answer"]
    require(set(ALL_DEV).isdisjoint(holdout | {7795, 11702, 10022, 2277, 118}), "Dev/holdout overlap!")

    fg0_by_seed, fg0_stats, ov_by_seed, bounds_by_seed, archives = {}, {}, {}, {}, {}
    for seed in protocol["seeds"]:
        warm_pt = Path(tight.source_paths(seed)["start"])
        _, schedule, right, prior_region, _ = trials.inputs(seed, recipe, holdout)
        frames = wall_recipe["inputs"][str(seed)]["weighted_shared_frames"]
        ov_sort, fg0_list, stats = select_combined_fg0(
            warm_pt, right, prior_region, prior_comb["surrounding_rows"][str(seed)], dev16, geom, booth.size,
        )
        orig_start, photo_start = build_arm_starts(seed, warm_pt, right, body_tensors, ov_sort, fg0_list, OUTPUT / f"seed{seed}" / "starts")
        ps_params = {k: v.cuda() for k, v in torch.load(photo_start, map_location="cuda", weights_only=True)["params"].items()}
        ctrs = previous.contrasts(ps_params, dev, booth.size)
        b_bounds = [round(max(50.0, min(ctrs) - 18.0), 2), round(max(ctrs) + 25.0, 2)]

        fg0_by_seed[str(seed)] = fg0_list
        ov_by_seed[str(seed)] = ov_sort
        fg0_stats[str(seed)] = stats
        bounds_by_seed[str(seed)] = b_bounds
        archives[seed] = (orig_start, photo_start, schedule, right, frames, b_bounds)
        print(f"Seed {seed} combined prep: {stats} | bounds={b_bounds}", flush=True)

    freeze(OUTPUT / "protected_protocol.json", {
        "runner_sha256": sha(Path(__file__)),
        "refit_body_sha256": sha(REFIT_BODY_PATH),
        "refit_verification_sha256": sha(REFIT_VERIFICATION_PATH),
        "activation_update": 0,
        "wall_weight": WALL_WEIGHT,
        "ov_z_min_m": OV_Z_MIN_M,
        "photo_update_scope": "heading_only (body[:1282] locked to multi-angle 939 refit across core + photo steps)",
        "bounds_by_seed": bounds_by_seed,
        "ov_sort_by_seed": ov_by_seed,
        "fg0_stats": fg0_stats,
        "fg0_rows": fg0_by_seed,
        "dev16_frames": list(ALL_DEV),
        "heldout_untouched": True,
    })

    summaries, dev16_rows, wall_cmp_rows, hashes = [], [], [], {}
    h_slab = tight.TextSlab(booth.regions["right"]["heading"])
    orig_photo_update = tight.photo_update

    def photo_update_heading(step, params, original, photo, slabs, source, size, *a, **kw):
        return orig_photo_update(step, params, original, photo, (h_slab, h_slab), source, size, *a, **kw)

    for seed, (orig_start, photo_start, schedule, right, frames, b_bounds) in archives.items():
        masks = previous.masks(booth, frames)
        fg0_tensor = torch.tensor(fg0_by_seed[str(seed)], dtype=torch.long, device="cuda")
        body = right[:BODY_ROWS]
        core_orders, weighted_orders = [], []
        for arm in replay.ARMS:
            start_pt = orig_start if arm == "original" else photo_start
            use_bounds = recipe["bounds_8bit"] if arm == "original" else b_bounds
            folder = OUTPUT / f"seed{seed}" / arm
            anchor = torch.load(start_pt, map_location="cpu", weights_only=True)["params"]
            with patch.object(previous, "WALL_WEIGHT", WALL_WEIGHT):
                if arm == "photos":
                    with patch.object(tight, "photo_update", side_effect=photo_update_heading):
                        previous.run(folder, seed, arm, "combined", start_pt, schedule, booth, photos, protocol, right, fg0_tensor, dev, wall, masks, use_bounds)
                else:
                    previous.run(folder, seed, arm, "combined", start_pt, schedule, booth, photos, protocol, right, fg0_tensor, dev, wall, masks, use_bounds)
            core_orders.append(protected.verify_training(seed, arm, folder, start_pt, schedule, protocol, body.cpu()))
            events = read_csv(trials.verified(folder, "updates.csv"))
            weighted_orders.append(trials.timeline([r for r in events if r["wall_emphasized"] == "1"]))

            endpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
            require(
                all(replay.tight.bit_equal(endpoint[k][fg0_tensor.cpu()], anchor[k][fg0_tensor.cpu()]) for k in endpoint),
                f"fg0 protected rows drifted in {seed}/{arm}",
            )
            if arm == "photos":
                require(
                    all(replay.tight.bit_equal(endpoint[k][body.cpu()], anchor[k][body.cpu()]) for k in endpoint),
                    f"photos body drifted in {seed}/{arm}",
                )
            hashes[f"{seed}/{arm}"] = sha(folder / "model.pt")
            summaries.extend(previous.summarize(folder, seed, arm))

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
            rows16 = fg0_dev.evaluate_dev16(model_gpu, body, dev16, geom, booth.size, answer)
            dev16_rows.extend({"seed": seed, "arm": arm, **r} for r in rows16)
            fit_ex = sum(r["full_exact"] for r in rows16 if r["frame"] in FIT_DEV)
            val_ex = sum(r["full_exact"] for r in rows16 if r["frame"] in VAL_DEV)
            b4_ex = sum(r["full_exact"] for r in rows16 if r["group"] == "baseline_4")
            w12_ex = sum(r["full_exact"] for r in rows16 if r["group"] == "wider_12")
            print(
                f"Seed {seed} {arm:8s} end1100: FIT={fit_ex}/8 VAL={val_ex}/8 (b4={b4_ex}/4 w12={w12_ex}/12) "
                f"cer={np.mean([r['full_cer'] for r in rows16]):.4f} fa={np.mean([r['front_alpha'] for r in rows16]):.4f}",
                flush=True,
            )
        require(core_orders[0] == core_orders[1] and len(core_orders[0]) == 1000 and weighted_orders[0] == weighted_orders[1],
                "Matched arm timeline mismatch")

    csv_rows(OUTPUT / "development.csv", summaries)
    csv_rows(OUTPUT / "dev16_evaluation.csv", dev16_rows)
    csv_rows(OUTPUT / "wall_comparison.csv", wall_cmp_rows)

    agg = {}
    for arm in replay.ARMS:
        sub_fit = [r for r in dev16_rows if r["arm"] == arm and r["frame"] in FIT_DEV]
        sub_val = [r for r in dev16_rows if r["arm"] == arm and r["frame"] in VAL_DEV]
        sub_b4 = [r for r in dev16_rows if r["arm"] == arm and r["group"] == "baseline_4"]
        sub_w12 = [r for r in dev16_rows if r["arm"] == arm and r["group"] == "wider_12"]
        sub_w = [r for r in wall_cmp_rows if r["arm"] == arm]
        agg[arm] = {
            "fit_exact": f"{sum(r['full_exact'] for r in sub_fit)}/{len(sub_fit)}",
            "val_exact": f"{sum(r['full_exact'] for r in sub_val)}/{len(sub_val)}",
            "b4_exact": f"{sum(r['full_exact'] for r in sub_b4)}/{len(sub_b4)}",
            "w12_exact": f"{sum(r['full_exact'] for r in sub_w12)}/{len(sub_w12)}",
            "all16_exact": f"{sum(r['full_exact'] for r in sub_fit + sub_val)}/{len(sub_fit) + len(sub_val)}",
            "all16_cer": round(float(np.mean([r["full_cer"] for r in sub_fit + sub_val])), 4),
            "all16_front_alpha": round(float(np.mean([r["front_alpha"] for r in sub_fit + sub_val])), 4),
            "wall_delta_vs_unweighted_db": round(float(np.mean([r["delta_vs_unweighted_db"] for r in sub_w])), 4),
            "wall_delta_vs_combined_db": round(float(np.mean([r["delta_vs_combined_db"] for r in sub_w])), 4),
            "off_panel_delta_vs_combined_db": round(float(np.mean([r["off_panel_delta_vs_combined_db"] for r in sub_w])), 4),
        }
    freeze(OUTPUT / "summary.json", {"elapsed_s": round(perf_counter() - t_start, 1), "endpoint_sha256": hashes, "results_by_arm": agg})
    write(OUTPUT / "verification.json", {
        "status": "verified",
        "sha256": {p.relative_to(OUTPUT).as_posix(): sha(p) for p in sorted(OUTPUT.rglob("*")) if p.is_file() and p.name != "verification.json"},
    })
    print("\n=== Step 4 Combined Dev Gate Summary ===")
    for arm, d in agg.items():
        print(f"  {arm:8s}: {d}")


if __name__ == "__main__":
    main()
