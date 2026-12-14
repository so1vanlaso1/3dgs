"""Test 2: Refit the same 1,282 body Gaussians across aligned FIT_DEV angles and check excluded VAL_DEV."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from gsplat import rasterization
from scipy.spatial.transform import Rotation
from torch.nn.functional import grid_sample

from probe_split_or_rescan_booth_wider_development import (
    ALL_DEV, BASELINE_DEV, BOOTH_DIR, FROZEN_REPLAY_DIR, PLANE_INIT_DIR,
    SELECTION_PATH, SEEDS, highpass_align, pose_geometry_metrics, render_crop, write_csv, write_json,
)
from register_split_or_rescan_stage2 import project, read, sha, transform
from run_split_or_rescan_booth_fg0_dev import build_aligned_dev_views
from run_split_or_rescan_booth_joint import BoothText
from run_split_or_rescan_stage3 import f32, load_png, render, render_state, ssim_map
from score_split_or_rescan_booth_joint import require
from score_split_or_rescan_stage2 import cer, ocr
from screen_split_or_rescan_booth_right import DIMENSIONS


OUTPUT_DIR = Path("results/split_or_rescan/stage4_booth_right_body_refit_dev_20261201")
BODY_ROWS = 1282
SH_DC = 0.28209479177387814

# Stratified 8/8 split inside the 16 disjoint booth.fit dev views (zero holdout!)
FIT_DEV = (11682, 12042, 10008, 11760, 684, 3270, 12000, 11382)
VAL_DEV = (11724, 11754, 11766, 12030, 3306, 3540, 10446, 11412)
STEPS = 300
SC_BOOST = 1.18
OPL_MIN = 2.8


def farthest_points(points: np.ndarray, k: int) -> np.ndarray:
    """Deterministic farthest-point sampling on 2D coordinates."""
    n = len(points)
    require(n >= k > 0, f"Need {k} points, got {n}")
    picked = np.empty(k, dtype=int)
    dist2 = np.full(n, np.inf)
    idx = int(np.argmin(np.sum((points - points.mean(axis=0)) ** 2, axis=1)))
    for i in range(k):
        picked[i] = idx
        d = points - points[idx]
        dist2 = np.minimum(dist2, d[:, 0] ** 2 + d[:, 1] ** 2)
        idx = int(np.argmax(dist2))
    return picked


def prepare_fit_targets(booth: BoothText, dev16: dict, geom: dict) -> dict[int, dict]:
    """Prepare rectified Frame-939 RGB targets, stroke masks, and ROI sampling grids per FIT_DEV view."""
    source = booth.setup["right"]["cameras"]["targeted"]["939"]
    src_bgr = load_png(source["image"], source["rgb_sha256"], cv2.IMREAD_COLOR)
    src_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)
    quad = booth.regions["right"]["line"]
    center = geom["center"]
    normal = geom["normal"]
    u_dir = geom["u_dir"]
    v_dir = geom["v_dir"]
    # Ensure orthogonal right-handed frame matching projection
    v_ortho = np.cross(normal, u_dir)
    v_ortho /= np.linalg.norm(v_ortho)
    plane = (center, np.column_stack((u_dir, v_ortho)), normal)

    from score_split_or_rescan_booth_projection import geometry as proj_geometry, warp_crop

    out = {}
    w, h = DIMENSIONS["line"]
    for f, vc in dev16.items():
        pose, k, ch = vc["pose"], vc["k"], vc["crop_h"]
        pixels, depths = project(quad, pose, k)
        require((depths > 0).all(), f"Negative depth on dev {f}")
        low = np.floor(pixels.min(axis=0)).astype(int) - 3
        high = np.ceil(pixels.max(axis=0)).astype(int) + 4
        roi_size = (int(high[0] - low[0]), int(high[1] - low[1]))
        roi_k = vc["k_t"].clone()
        roi_k[:2, 2] -= roi_k.new_tensor(low)

        yy, xx = np.indices((h, w))
        sample = transform(np.column_stack([xx.ravel(), yy.ravel()]), np.linalg.inv(ch)) - low
        grid = (2.0 * sample / (np.array(roi_size) - 1.0) - 1.0).reshape(1, h, w, 2)

        h939, tuv939, _, _ = proj_geometry(source, {"pose": pose, "k_opencv": k}, *plane, ch, (w, h), booth.size)
        chans = [warp_crop(ch_i, h939, ch, (w, h), tuv939, native=True) for ch_i in cv2.split(src_rgb)]
        require(all(bool(sup.all()) for _, sup in chans), f"Incomplete 939 warp on {f}")
        patch_rgb = cv2.merge([c for c, _ in chans])
        patch_g = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
        light = patch_g >= np.percentile(patch_g, 80)
        bg_rgb = np.median(patch_rgb[light], axis=0) / 255.0
        local_bg = cv2.morphologyEx(patch_g, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        stroke = (local_bg.astype(np.float32) - patch_g.astype(np.float32)) >= 10.0

        # Also warp full quad interior mask in crop coordinates (all pixels inside quad = 1)
        out[f] = {
            **vc,
            "roi_size": roi_size,
            "roi_k": roi_k,
            "grid": vc["view_t"].new_tensor(grid),
            "target_rgb": vc["view_t"].new_tensor(patch_rgb) / 255.0,
            "target_u8": patch_g,
            "bg_rgb_t": vc["view_t"].new_tensor(bg_rgb),
            "weight": 1.0 + 3.0 * vc["view_t"].new_tensor(stroke.astype(np.float32)),
            "stroke_mask": stroke,
            "blank_mask": light,
            "patch_rgb_u8": patch_rgb,
        }
    return out


def init_planar_parameterization(booth: BoothText, targets: dict, geom: dict):
    """Initialize strictly coplanar (z=0) 1,282 body Gaussians from Frame-939 plane_init."""
    pi43 = torch.load(PLANE_INIT_DIR / "seed43/initialized/model.pt", map_location="cuda", weights_only=True)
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
    sx0 = (pi43["scales"][bidx, 0] + sc_off).clone()
    sy0 = (pi43["scales"][bidx, 1] + sc_off).clone()
    sz0 = pi43["scales"][bidx, 2].clone()
    theta0 = torch.zeros_like(u0)
    op_logit0 = pi43["opacities"][bidx].clone().clamp_min(OPL_MIN)
    rgb0 = (pi43["sh0"][bidx, 0] * SH_DC + 0.5).clamp(0.0, 1.0).clone()

    basis_mat = np.column_stack((u_dir, v_dir, normal))
    base_quat_xyzw = Rotation.from_matrix(basis_mat).as_quat()
    base_quat_wxyz = f32([base_quat_xyzw[3], base_quat_xyzw[0], base_quat_xyzw[1], base_quat_xyzw[2]])
    quad = booth.regions["right"]["line"]
    quad_u = (quad - center) @ u_dir
    quad_v = (quad - center) @ v_dir
    bounds = {
        "u_min": float(quad_u.min()), "u_max": float(quad_u.max()),
        "v_min": float(quad_v.min()), "v_max": float(quad_v.max()),
        "c_t": c_t, "u_t": u_t, "v_t": v_t, "n_t": n_t,
        "base_q": base_quat_wxyz, "sz": sz0,
    }
    return u0, v0, z0, sx0, sy0, theta0, op_logit0, rgb0, bounds


def decode_body_tensors(uv_z, sx, sy, theta, op_logit, rgb, bounds):
    """Build (means, quats, scales, opacity, color) on GPU with planar z-layer separation & quad clamping."""
    u, v, z_fixed = uv_z
    means = (
        bounds["c_t"][None]
        + u[:, None] * bounds["u_t"][None]
        + v[:, None] * bounds["v_t"][None]
        + z_fixed[:, None] * bounds["n_t"][None]
    )
    # Compose base planar orientation with in-plane rotation by theta around normal (local z axis):
    # q_rot_z = [cos(t/2), 0, 0, sin(t/2)] on the right of base_q -> rotates local tangent x,y around local z
    half = 0.5 * theta
    c, s = torch.cos(half), torch.sin(half)
    w0, x0, y0, z0 = bounds["base_q"]
    quats = torch.stack((
        w0 * c - z0 * s,
        x0 * c + y0 * s,
        y0 * c - x0 * s,
        z0 * c + w0 * s,
    ), dim=1)
    scales = torch.stack((sx.exp(), sy.exp(), bounds["sz"].exp()), dim=1)
    return means, quats, scales, op_logit.sigmoid(), rgb


def fit_body_1282(booth: BoothText, dev16: dict, targets: dict, geom: dict):
    """Fit all 1,282 right body Gaussians (scales, in-plane orientation, opacity >= 0.94, RGB) across all 8 FIT_DEV views."""
    u0, v0, z0, sx0, sy0, th0, opl0, rgb0, bounds = init_planar_parameterization(booth, targets, geom)

    sx_param = torch.nn.Parameter(sx0.clone())
    sy_param = torch.nn.Parameter(sy0.clone())
    th_param = torch.nn.Parameter(th0.clone())
    opl_param = torch.nn.Parameter(opl0.clone())
    rgb_param = torch.nn.Parameter(rgb0.clone())

    opt = torch.optim.Adam([
        {"params": [rgb_param], "lr": 0.015},
        {"params": [opl_param], "lr": 0.020},
        {"params": [sx_param, sy_param], "lr": 0.0025},
        {"params": [th_param], "lr": 0.0025},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=0.05)

    rng = np.random.default_rng(7)
    best = None
    trace = []
    answer = booth.setup["right"]["answer"]

    for step in range(STEPS + 1):
        if step in (0, 150, 200, 250, 300):
            with torch.no_grad():
                body_state = decode_body_tensors((u0, v0, z0), sx_param, sy_param, th_param, opl_param, rgb_param, bounds)
                m_b, q_b, s_b, op_b, col_b = body_state
                fit_ex, fit_cer, val_ex, val_cer = 0, [], 0, []
                mean_alpha_fit = []
                for split_name, flist in (("FIT", FIT_DEV), ("VAL", VAL_DEV)):
                    for f in flist:
                        td = targets[f]
                        bg_t = td["bg_rgb_t"][None]
                        rgb_r, al_r, _ = rasterization(
                            m_b, q_b, s_b, op_b, col_b,
                            td["view_t"][None], td["k_t"][None], *booth.size,
                            packed=True, near_plane=0.05, far_plane=20.0, backgrounds=bg_t,
                        )
                        u8 = rgb_r[0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
                        crop_g = cv2.warpPerspective(cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY), td["crop_h"], DIMENSIONS["line"], flags=cv2.INTER_LINEAR)
                        pred = ocr(crop_g)
                        cval = cer(pred, answer)
                        if split_name == "FIT":
                            fit_ex += int(pred == answer)
                            fit_cer.append(cval)
                            al_w = cv2.warpPerspective(al_r[0, ..., 0].cpu().numpy(), td["crop_h"], DIMENSIONS["line"], flags=cv2.INTER_LINEAR)
                            mean_alpha_fit.append(float(al_w[1:-1, 1:-1].min()))
                        else:
                            val_ex += int(pred == answer)
                            val_cer.append(cval)
                min_alpha = min(mean_alpha_fit)
                print(
                    f"  step={step:4d}: FIT body_iso={fit_ex}/{len(FIT_DEV)} (cer={np.mean(fit_cer):.4f}) | "
                    f"VAL body_iso={val_ex}/{len(VAL_DEV)} (cer={np.mean(val_cer):.4f}) | min_alpha={min_alpha:.4f}",
                    flush=True,
                )
                # Select checkpoint strictly by FIT_DEV metrics (never tune on VAL_DEV!)
                key = (-fit_ex, float(np.mean(fit_cer)), -round(min_alpha, 3), step)
                if step > 0 and (best is None or key < best[0]):
                    best = (key, step, {
                        "means": m_b.detach().clone(),
                        "quats": q_b.detach().clone(),
                        "scales": torch.log(s_b).detach().clone(),
                        "opacities": opl_param.detach().clone(),
                        "sh0": ((rgb_param - 0.5) / SH_DC)[:, None].detach().clone(),
                    })
        if step == STEPS:
            break

        opt.zero_grad(set_to_none=True)
        m_b, q_b, s_b, op_b, col_b = decode_body_tensors((u0, v0, z0), sx_param, sy_param, th_param, opl_param, rgb_param, bounds)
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
        loss = torch.stack(step_losses).mean()
        loss.backward()
        opt.step()
        scheduler.step()

        with torch.no_grad():
            rgb_param.clamp_(0.0, 1.0)
            opl_param.clamp_(OPL_MIN, 8.0)
            sx_param.clamp_(np.log(0.0005), np.log(0.0028))
            sy_param.clamp_(np.log(0.0005), np.log(0.0028))
            th_param.clamp_(-np.pi / 2.0, np.pi / 2.0)

        trace.append({"step": step + 1, "frame": -1, "loss": float(loss.detach())})

    return best[1], best[2], trace


@torch.no_grad()
def select_ov_sort_rows(model: dict, right_all: np.ndarray, dev16: dict, geom: dict, booth_size: tuple[int, int]):
    """Identify non-right Gaussians overlapping dev16 crops in front or depth-inverting (-20mm..+250mm, cam_z < near_body + 3mm)."""
    body_idx = torch.from_numpy(right_all[:BODY_ROWS].copy()).cuda()
    m_all = model["means"]
    c_t = f32(geom["center"])
    u_t = f32(geom["u_dir"])
    v_t = f32(np.cross(geom["normal"], geom["u_dir"]) / np.linalg.norm(np.cross(geom["normal"], geom["u_dir"])))
    n_t = f32(geom["normal"])
    zn = (m_all - c_t) @ n_t
    un = (m_all - c_t) @ u_t
    vn = (m_all - c_t) @ v_t
    b_uv = torch.stack((un[body_idx], vn[body_idx]), dim=1)
    non_right = torch.ones(len(m_all), dtype=torch.bool, device="cuda")
    non_right[torch.from_numpy(right_all.copy()).cuda()] = False

    ov_sort = set()
    for _, vc in dev16.items():
        _, _, meta = render(model, vc["view_t"], vc["k_t"], booth_size)
        xy = meta["means2d"].cpu().numpy()
        rad = meta["radii"].cpu().numpy() + 1
        gids = meta["gaussian_ids"].cpu().numpy()
        qd = vc["quad2d"]
        low, high = qd.min(0), qd.max(0)
        pose = vc["view_t"][:3]
        cam_z = (pose[2, :3] @ m_all.T) + pose[2, 3]
        b_cz = cam_z[body_idx]
        for i in np.flatnonzero(((xy + rad >= low) & (xy - rad <= high)).all(1)):
            gid = int(gids[i])
            if not non_right[gid] or float(zn[gid]) < -0.020:
                continue
            x0, y0 = xy[i] - rad[i]
            x1, y1 = xy[i] + rad[i]
            if cv2.intersectConvexConvex(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), qd)[0] > 0:
                duv = (b_uv[:, 0] - un[gid]) ** 2 + (b_uv[:, 1] - vn[gid]) ** 2
                near_bz = float(b_cz[duv.argmin()])
                if float(zn[gid]) > -0.002 or float(cam_z[gid]) < near_bz + 0.003:
                    ov_sort.add(gid)
    return sorted(ov_sort)


@torch.no_grad()
def evaluate_model(booth: BoothText, dev16: dict, targets: dict, body_tensors: dict[str, torch.Tensor], geom: dict):
    """Check isolated body_iso AND full / no_front / no_ov_sort booth renders across FIT_DEV and excluded VAL_DEV."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    answer = booth.setup["right"]["answer"]
    c_t = torch.from_numpy(geom["center"]).cuda().float()
    n_t = torch.from_numpy(geom["normal"]).cuda().float()

    rows = []
    m_iso = {
        "means": body_tensors["means"], "quats": body_tensors["quats"],
        "scales": body_tensors["scales"], "opacities": body_tensors["opacities"],
        "sh0": body_tensors["sh0"],
        "shN": torch.zeros((BODY_ROWS, 15, 3), device="cuda", dtype=torch.float32),
    }
    for f, td in targets.items():
        split_name = "FIT_DEV" if f in FIT_DEV else "VAL_DEV"
        crop_iso, al_iso = render_crop(
            m_iso, td["pose"], td["k"], td["crop_h"], booth.size,
            subset=torch.arange(BODY_ROWS, device="cuda"), bg_rgb=td["bg_rgb_t"].cpu().numpy(),
        )
        pred_iso = ocr(crop_iso)
        _, _, dx, dy = highpass_align(crop_iso, td["target_u8"], rx=10, ry=10)
        rows.append({
            "seed": 0, "base_booth": "isolated", "mode": "body_iso", "split": split_name,
            "frame": f, "group": td["group"], "distance_m": round(td["geom"]["distance_m"], 3),
            "azimuth_deg": round(td["geom"]["azimuth_deg"], 1),
            "exact": int(pred_iso == answer), "cer": round(cer(pred_iso, answer), 4),
            "alpha_min": round(float(al_iso[1:-1, 1:-1].min()), 4), "dx_vs939": dx, "dy_vs939": dy, "ocr": pred_iso,
        })

    ov_sort_counts = {}
    for seed in SEEDS:
        with np.load(BOOTH_DIR / f"seed{seed}/reserved/allocation.npz") as alloc:
            right_all = alloc["right"].copy()
            body_idx = torch.from_numpy(right_all[:BODY_ROWS].copy()).cuda()
        non_body = torch.ones(120064, dtype=torch.bool, device="cuda")
        non_body[body_idx] = False

        for base_name, path_fn in (
            ("plane_init", lambda s: PLANE_INIT_DIR / f"seed{s}/initialized/model.pt"),
            ("start_0", lambda s: FROZEN_REPLAY_DIR / f"seed{s}/start.pt"),
        ):
            raw = torch.load(path_fn(seed), map_location="cuda", weights_only=True)
            model = raw["params"] if base_name == "start_0" else raw
            model = {k: v.clone() for k, v in model.items()}
            for k in ("means", "quats", "scales", "opacities", "sh0"):
                model[k][body_idx] = body_tensors[k]
            model["shN"][body_idx] = 0

            zn = (model["means"] - c_t) @ n_t
            no_front_mask = ~(non_body & (zn > 0.0005))
            ov_rows = select_ov_sort_rows(model, right_all, dev16, geom, booth.size)
            ov_sort_counts[f"seed{seed}/{base_name}"] = len(ov_rows)
            no_ov_mask = torch.ones(len(model["means"]), dtype=torch.bool, device="cuda")
            if ov_rows:
                no_ov_mask[ov_rows] = False

            for mode_name, sub in (("full", None), ("no_front", no_front_mask), ("no_ov_sort", no_ov_mask)):
                for f, td in targets.items():
                    split_name = "FIT_DEV" if f in FIT_DEV else "VAL_DEV"
                    crop_g, _ = render_crop(model, td["pose"], td["k"], td["crop_h"], booth.size, subset=sub)
                    pred = ocr(crop_g)
                    _, _, dx, dy = highpass_align(crop_g, td["target_u8"], rx=10, ry=10)
                    rows.append({
                        "seed": seed, "base_booth": base_name, "mode": mode_name, "split": split_name,
                        "frame": f, "group": td["group"], "distance_m": round(td["geom"]["distance_m"], 3),
                        "azimuth_deg": round(td["geom"]["azimuth_deg"], 1),
                        "exact": int(pred == answer), "cer": round(cer(pred, answer), 4),
                        "alpha_min": "", "dx_vs939": dx, "dy_vs939": dy, "ocr": pred,
                    })

    write_csv(OUTPUT_DIR / "evaluation.csv", rows)
    return rows, ov_sort_counts


def main():
    cv2.setNumThreads(2)
    t0 = perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frozen = read(BOOTH_DIR / "input_freeze.json")
    selected = read(SELECTION_PATH)
    frozen["panels"]["right"]["roles"]["targeted"] = selected["selected_right_pair"]
    frozen["panels"]["right"]["cameras"]["targeted"] = selected["right_cameras"]
    booth = BoothText(BOOTH_DIR, frozen)

    holdout = set(int(x) for x in booth.room) | {7795, 11702, 10022, 2277, 118}
    require(set(ALL_DEV).isdisjoint(holdout) and set(FIT_DEV).isdisjoint(set(VAL_DEV)), "Dev/Val/Holdout overlap!")

    dev16, geom = build_aligned_dev_views(booth)
    targets = prepare_fit_targets(booth, dev16, geom)
    print(f"Fitting 1,282 body Gaussians across {len(FIT_DEV)} aligned views (excluding {len(VAL_DEV)} VAL_DEV views)...", flush=True)
    best_step, body_tensors, trace = fit_body_1282(booth, dev16, targets, geom)
    write_csv(OUTPUT_DIR / "fit_trace.csv", trace)
    torch.save({k: v.cpu() for k, v in body_tensors.items()}, OUTPUT_DIR / "fitted_body_1282.pt")
    rows, ov_sort_counts = evaluate_model(booth, dev16, targets, body_tensors, geom)

    print(f"\n=== Test 2 Summary (best FIT_DEV step={best_step}, elapsed={perf_counter()-t0:.1f}s) ===")
    summary = {}
    for base_name, mode_name in (
        ("isolated", "body_iso"),
        ("plane_init", "full"),
        ("plane_init", "no_front"),
        ("plane_init", "no_ov_sort"),
        ("start_0", "full"),
        ("start_0", "no_front"),
        ("start_0", "no_ov_sort"),
    ):
        for split_name in ("FIT_DEV", "VAL_DEV"):
            sub = [r for r in rows if r["base_booth"] == base_name and r["mode"] == mode_name and r["split"] == split_name]
            ex = sum(int(r["exact"]) for r in sub)
            mc = round(float(np.mean([float(r["cer"]) for r in sub])), 4)
            mdx = round(float(np.mean([abs(int(r["dx_vs939"])) for r in sub])), 2)
            print(f"  {base_name:10s} {mode_name:10s} {split_name:7s}: exact={ex:2d}/{len(sub):2d} | mean_cer={mc:.4f} | mean_|dx|={mdx:.2f}px")
            summary[f"{base_name}/{mode_name}/{split_name}"] = {"exact": f"{ex}/{len(sub)}", "mean_cer": mc, "mean_abs_dx": mdx}

    write_json(OUTPUT_DIR / "summary.json", {
        "fit_dev": list(FIT_DEV), "val_dev": list(VAL_DEV), "best_step": best_step,
        "sc_boost": SC_BOOST, "opl_min": OPL_MIN, "body_rows": BODY_ROWS,
        "ov_sort_counts": ov_sort_counts, "summary": summary,
    })
    write_json(OUTPUT_DIR / "verification.json", {
        "status": "verified",
        "sha256": {p.relative_to(OUTPUT_DIR).as_posix(): sha(p) for p in sorted(OUTPUT_DIR.rglob("*")) if p.is_file() and p.name != "verification.json"},
    })


if __name__ == "__main__":
    main()
