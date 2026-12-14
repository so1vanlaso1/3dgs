"""Run the frozen five-arm Split or Rescan pilot and its native A replay controls."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import subprocess
import time

import cv2
from fused_ssim import FusedSSIMMap, fused_ssim
import numpy as np
import torch

from gsplat import rasterization
from gsplat.strategy import BudgetStrategy
from probe_split_or_rescan_cap import (
    COUNT, FIRST_EVENT, OUTPUT as PROBE, RATES, SCHEDULE_END, SEED,
    GrowthReceipt, init_gaussians, model_digest, optimizers_for,
)
from iphone_rescan_a05 import load_scan, render_state
from register_split_or_rescan_stage2 import STAGE1, read, sha, write
from requalify_split_or_rescan_line import OUTPUT as QUALIFICATION
from score_split_or_rescan_stage2 import centered_crop, ocr
from stray_painter import camera_arrays


OUTPUT = PROBE.with_name("stage3_pilot_20261130")
UPDATES = 1000
HORIZONS = (0, 100, 500, UPDATES)
ARMS = ("A_live", "A", "A_repeat", "B", "C", "D", "E")
SPLIT_ARMS = {"B", "D"}
MASS_MIN = 1.
RESPONSIBILITY_MIN = .01
SCORE_TOLERANCES = {"max_crop_pixel_error": 2, "mean_crop_pixel_error": .05,
                    "psnr_db": .02, "ssim": .001, "edge_f1": .01,
                    "exact_ocr_and_cer_required": True}


def csv_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def load_png(path, digest, mode):
    path = Path(path)
    if sha(path) != digest:
        raise ValueError(f"Changed Stage 3 input {path}")
    image = cv2.imread(str(path), mode)
    if image is None:
        raise ValueError(f"Unreadable Stage 3 input {path}")
    return image


def render(params, pose, intrinsics, size, *, absgrad=False):
    return rasterization(*render_state(params), pose[None], intrinsics[None], *size,
                         sh_degree=0, packed=True, near_plane=.05, far_plane=20., absgrad=absgrad)


def f32(value):
    return torch.as_tensor(value, device="cuda", dtype=torch.float32)


def fit_loss(pred, rgb):
    l1 = (pred - rgb).abs().mean()
    ssim = fused_ssim(pred.permute(0, 3, 1, 2).contiguous(),
                      rgb.permute(0, 3, 1, 2).contiguous(), padding="valid")
    return .8 * l1 + .2 * (1 - ssim)


def ssim_map(pred, rgb, train):
    return FusedSSIMMap.apply(.01 ** 2, .03 ** 2, pred.permute(0, 3, 1, 2).contiguous(),
                              rgb.permute(0, 3, 1, 2).contiguous(), "same", train)


def supplemental_view(row, size):
    record = row["valid_mask"]
    gray = load_png(record["path"], record["sha256"], cv2.IMREAD_GRAYSCALE)
    mask = gray > 0
    if tuple(row["image_size"]) != size or mask.shape != size[::-1] or mask.sum() != record["positive_pixels"]:
        raise ValueError(f"Bad supplemental mask {row['frame_id']}")
    rgb = load_png(row["image_path"], row["image_file_sha256"], cv2.IMREAD_COLOR)
    if rgb.shape[:2] != mask.shape:
        raise ValueError(f"Bad supplemental dimensions {row['frame_id']}")
    x, y, w, h = cv2.boundingRect(gray)
    # Include the full SSIM halo and score only centers whose windows are entirely valid.
    bounds = np.s_[max(y - 5, 0):y + h + 5, max(x - 5, 0):x + w + 5]
    inner = cv2.erode(gray, np.ones((11, 11), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if not inner.any():
        raise ValueError(f"No valid SSIM windows for {row['frame_id']}")
    details = {"l1_pixels": int(mask.sum()), "ssim_centers": int(inner.sum())}
    return (f32(row["world_to_camera"]), f32(row["gsplat_K_native"]), bounds,
            f32(cv2.cvtColor(rgb[bounds], cv2.COLOR_BGR2RGB))[None] / 255.,
            torch.from_numpy(mask[bounds].copy()).cuda(), torch.from_numpy(inner[bounds].copy()).cuda()), details


def update(step, params, optimizers, sample, size, stats=None):
    pose, intrinsics, rgb, supplemental = sample
    optimizers["means"].param_groups[0]["lr"] = RATES["means"] * .01 ** (step / (SCHEDULE_END - 1))
    pred, _, info = render(params, pose, intrinsics, size, absgrad=stats is not None)
    if stats is not None:
        strategy, state = stats
        strategy.step_pre_backward(params, optimizers, state, step, info)
        strategy.observe_image(params, state, step, info, pred, rgb)
    if supplemental is None:
        loss = fit_loss(pred, rgb)
    else:
        bounds, mask, inner = supplemental
        pred = pred[:, bounds[0], bounds[1], :]
        loss = .8 * (pred - rgb).abs()[:, mask].mean() + .2 * (1 - ssim_map(pred, rgb, True)[:, :, inner].mean())
    loss.backward()
    for opt in optimizers.values():
        opt.step()
        opt.zero_grad(set_to_none=True)
    if stats is not None:
        if step < FIRST_EVENT:
            strategy.step_post_backward(params, optimizers, state, step, info, packed=True)
        else:
            strategy._update_state(params, state, info, packed=True)
    return float(loss.detach())


def allocate(out, saved, eligible, native):
    eligible_outside = np.setdiff1d(eligible, native)
    gradients = (saved["strategy"]["grad2d"] / saved["strategy"]["count"].clamp_min(1)).numpy()
    frozen_support = read(PROBE / "target_support.json")
    by_k, audit = {}, {}
    with np.load(PROBE / "target_support_by_parent.npz") as mass:
        for k in (4, 8):
            total, inside = mass[f"valid_{k}"], mass[f"inside_{k}"]
            responsibility = np.clip(inside / np.maximum(total, 1e-8), 0, 1)
            score = responsibility * gradients
            supported = np.flatnonzero((total >= MASS_MIN) & (responsibility >= RESPONSIBILITY_MIN))
            pool = np.intersect1d(supported, eligible_outside)
            by_k[k] = pool[np.lexsort((pool, -score[pool]))]
            audit[str(k)] = {"supported": len(supported), "eligible_outside_native": len(pool),
                            "supported_but_ineligible": len(np.setdiff1d(supported, eligible)),
                            "native_with_nonzero_mass": int((inside[native] > 0).sum())}
            if k == 8:
                ranking = {"target_mass": inside, "total_mass": total, "responsibility": responsibility,
                           "absgrad": gradients, "target_score": score, "target_rank": by_k[k]}
    dose = len(native) // 4
    if dose == 0 or len(by_k[8]) < dose or len(by_k[4]) < dose:
        raise ValueError("The frozen responsibility floor does not support the fixed swap dose")
    overlap = len(set(by_k[4][:dose]) & set(by_k[8][:dose]))
    if overlap < math.ceil(.875 * dose):
        raise ValueError("The fixed swap dose is unstable under contribution query truncation")
    selected = by_k[8][:dose]
    np.savez_compressed(out / "allocation.npz", **ranking, added_ids=selected, native_ids=native, eligible_ids=eligible)
    write(out / "allocation.json", {"k": 8, "k_sensitivity": audit, "top_k_overlap": overlap,
                                    "initial_mask_views": frozen_support["masks"],
                                    "minimum_weight_pixel_mass": MASS_MIN, "minimum_responsibility": RESPONSIBILITY_MIN,
                                    "denominator_floor": 1e-8, "target_score": "responsibility * mean event AbsGrad",
                                    "target_tie_break": "lower row ID", "swaps": dose,
                                    "target_parent_ids": selected.tolist(),
                                    "displacement": "lowest native score first among K=8 zero-target-mass selections; lower ID breaks ties"})
    return selected, ranking["target_mass"]


class ForkReceipt(GrowthReceipt):
    def __init__(self, additions, inside):
        self.additions = additions
        self.inside = inside
        self.displaced = np.empty(0, dtype=np.int64)
        self.actual_split = None

    def on_growth_selection(self, step, target, candidates, score, duplicated, split):
        super().on_growth_selection(step, target, candidates, score, duplicated, split)
        native = self.event["selected_split_ids"].numpy()
        self.native_scores = score.detach().cpu().numpy()[native]
        if self.additions is not None:
            replaceable = native[self.inside[native] == 0]
            native_scores = score.detach().cpu().numpy()
            self.displaced = replaceable[np.lexsort((replaceable, native_scores[replaceable]))][:len(self.additions)]
            if len(self.displaced) != len(self.additions):
                raise ValueError("Insufficient replaceable native slots")
            split[self.displaced.tolist()] = False
            split[self.additions.tolist()] = True
        self.actual_split = split.nonzero().flatten().cpu().numpy()


def save_crop(path, params, packet, reference, size):
    pose, intrinsics = packet
    with torch.no_grad():
        rgb, _, _ = render(params, pose, intrinsics, size)
        gray = cv2.cvtColor(rgb[0].clamp(0, 1).mul(255).round().byte().cpu().numpy(), cv2.COLOR_RGB2GRAY)
    crop = centered_crop(gray, np.asarray(reference["crop_homography_native"]), tuple(reference["dimensions_px"]))
    if not cv2.imwrite(str(path), crop):
        raise OSError(f"Could not write {path}")
    return sha(path)


def save_state(path, params, optimizers, state, rng, step):
    torch.save({"step": step, "camera_cursor": step + 1, "params": params.state_dict(), "strategy": state,
                "optimizers": {key: opt.state_dict() for key, opt in optimizers.items()},
                "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                "numpy_rng": rng.bit_generator.state}, path)


def restore(source, rng):
    packet = torch.load(source, map_location="cpu", weights_only=True)
    params = torch.nn.ParameterDict({name: value.cuda() for name, value in packet["params"].items()})
    optimizers = optimizers_for(params)
    for key, opt in optimizers.items():
        opt.load_state_dict(packet["optimizers"][key])
    state = {key: value.cuda() if torch.is_tensor(value) else value for key, value in packet["strategy"].items()}
    torch.set_rng_state(packet["cpu_rng"])
    torch.cuda.set_rng_state(packet["cuda_rng"])
    rng.bit_generator.state = packet["numpy_rng"]
    return params, optimizers, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    stage2_verification = read(QUALIFICATION / "verification.json")["payload_sha256"]
    archive_verification = read(STAGE1 / "verification.json")["payload_sha256"]
    for item, digest in archive_verification.items():
        path = STAGE1 / item
        if sha(path) != digest:
            raise ValueError(f"Changed Stage 1 input {path}")
    paths = [PROBE / name for name in ("before_first_refinement.pt", "growth_ids.npz", "protocol.json",
                                       "summary.json", "training_sequence.npy", "target_support.json",
                                       "target_support_by_parent.npz")]
    paths += [QUALIFICATION / name for name in ("qualified_cameras.json", "selected_reference.json",
                                                "score_mask.png", "pose_qualification.json")]
    inputs = {path.as_posix(): sha(path) for path in paths}
    if any(stage2_verification[name] != digest for name, digest in inputs.items()):
        raise ValueError("Changed Stage 2 or probe payload")
    size, images, cameras, _ = load_scan(STAGE1, load_mesh=False)
    views, ks, _ = camera_arrays(cameras, size)
    fit, heldout = cameras["fit"], cameras["heldout"]
    prior = read(PROBE / "protocol.json")
    saved = torch.load(PROBE / "before_first_refinement.pt", map_location="cpu", weights_only=True)
    sequence = np.load(PROBE / "training_sequence.npy")
    if saved["camera_cursor"] != FIRST_EVENT + 1 or not np.isin(sequence, fit).all():
        raise ValueError("Frozen sequence is inconsistent with the fit-only pre-event checkpoint")
    strategy = BudgetStrategy(**prior["strategy"])
    with np.load(PROBE / "growth_ids.npz") as growth:
        native, eligible = growth["selected_split_ids"], growth["eligible_ids"]
    additions, mass = allocate(out, saved, eligible, native)
    handoff = read(QUALIFICATION / "qualified_cameras.json")
    reference = read(QUALIFICATION / "selected_reference.json")
    if handoff["stage3_booth_gate"] != "PASS" or len(handoff["targeted"]) != 2 or len(handoff["extra_wide"]) != 2:
        raise ValueError("Two matched pairs and a score reference are required")
    score_camera = handoff["scoring_camera"]
    if score_camera["frame_id"] != reference["source_frame"]:
        raise ValueError("Reference camera mismatch")
    source = load_png(score_camera["image_path"], reference["source_image_file_sha256"], cv2.IMREAD_GRAYSCALE)
    source_crop = centered_crop(source, np.asarray(reference["crop_homography_native"]), tuple(reference["dimensions_px"]))
    if ocr(source_crop) != reference["answer"] or not cv2.imwrite(str(out / "source_crop.png"), source_crop):
        raise ValueError("Frozen reference image no longer passes exact OCR")
    packet = (f32(score_camera["world_to_camera"]), f32(score_camera["gsplat_K_native"]))
    extra, masks = {}, {}
    for row in handoff["targeted"] + handoff["extra_wide"]:
        frame = row["frame_id"]
        extra[frame], masks[frame] = supplemental_view(row, size)
    scheduled = []
    start = saved["camera_cursor"]
    for offset in range(UPDATES):
        step = start + offset
        base = int(sequence[step])
        reserved = (offset + 1) % 10 == 0
        pair = (offset // 10) % 2
        targeted = handoff["targeted"][pair]["frame_id"] if reserved else base
        wide = handoff["extra_wide"][pair]["frame_id"] if reserved else base
        scheduled.append({"step": step, "reserved": reserved, "A": base, "B": base,
                          "C": targeted, "D": targeted, "E": wide})
    csv_rows(out / "schedule.csv", scheduled)
    tesseract = subprocess.check_output(["tesseract", "--version"], text=True).strip()
    write(out / "protocol.json", {
        "seed": SEED, "fork_step_zero_based": FIRST_EVENT, "scheduled_post_fork_updates_per_arm": UPDATES,
        "comparison_horizons": HORIZONS, "arm_order_including_replay_controls": ARMS,
        "size": size, "growth_policy": "one ordinary native event at the fork with zero realized pruning; "
        "B/D override 16 parent IDs in native selection callback; no subsequent growth, pruning or reset",
        "strategy": asdict(strategy), "lr": RATES, "means_decay_end": SCHEDULE_END - 1,
        "loss": "0.8 RGB L1 + 0.2 DSSIM; initial full images and native valid SSIM; "
        "supplemental L1 on frozen valid pixels and DSSIM on centers with fully valid 11x11 support",
        "supplemental_pixels": masks, "supplemental_reservation": "every 10th update, alternate two photos",
        "score_reference": score_camera, "reference_definition": reference, "source_crop_sha256": sha(out / "source_crop.png"),
        "scoring": {"ocr": tesseract, "preprocessing": "gray, Otsu, 3x bicubic, 16 white pixels, eng psm7; strip only",
                    "local_metrics": "frozen grayscale rectified mask; RGB-reference decoder grayscale; "
                    "PSNR; 7x7 interior uniform SSIM; 1 minus Canny(50,120) F1 with one-pixel cross tolerance; exact F1 diagnostic",
                    "room_metrics": "all 76 Newscan heldout frames under recorded poses, full-frame and off-target native RGB "
                    "PSNR and Gaussian 11x11 SSIM; exclude projected Stage 1 panel and 24 image pixels of halo",
                    "heldout_room_ids": heldout.tolist(), "saved_room_ids": heldout[np.linspace(0, len(heldout) - 1, 6, dtype=int)].tolist()},
        "room_panel_corners_m": read(STAGE1 / "initial_inputs.json")["board"]["plane_corners_world_m"],
        "replay_tolerances": SCORE_TOLERANCES, "replay_state": "exact IDs, operation counts, optimizer update counts and camera order; "
        "record full model/optimizer/strategy hashes and RNG; explicitly quantify divergence if state hashes differ",
        "frozen_payload_sha256": inputs, "schedule_sha256": sha(out / "schedule.csv"),
        "allocation_sha256": sha(out / "allocation.npz"), "stage1_verification_sha256": sha(STAGE1 / "verification.json"),
        "python_script_sha256": sha(Path(__file__)), "torch": str(torch.__version__), "opencv": cv2.__version__,
        "gpu": torch.cuda.get_device_name()})

    def fit_sample(frame):
        return views[frame], ks[frame], images[frame][None].float() / 255., None

    def extra_sample(frame):
        pose, k, bounds, rgb, mask, inner = extra[frame]
        return pose, k, rgb, (bounds, mask, inner)

    def setup_live(rng):
        torch.manual_seed(SEED)
        generated = np.concatenate([rng.permutation(fit) for _ in range(math.ceil(SCHEDULE_END / len(fit)))])[:SCHEDULE_END]
        if not np.array_equal(generated, sequence):
            raise ValueError("Uninterrupted baseline camera stream does not reproduce the probe")
        params = init_gaussians(rng)
        optimizers = optimizers_for(params)
        center = cameras["positions_m"][fit]
        scale = float(1.1 * np.linalg.norm(center - center.mean(axis=0), axis=1).max())
        state = strategy.initialize_state(scale)
        for step, frame in enumerate(sequence[:start]):
            update(step, params, optimizers, fit_sample(int(frame)), size, (strategy, state))
        return params, optimizers, state

    for arm in ARMS:
        print(f"Starting {arm}", flush=True)
        folder = out / arm
        folder.mkdir()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        wall = time.perf_counter()
        rng = np.random.default_rng(SEED)
        params, optimizers, state = setup_live(rng) if arm == "A_live" else restore(PROBE / "before_first_refinement.pt", rng)
        prefix_time = time.perf_counter() - wall
        pre = model_digest(params, optimizers, state)
        pre_crop = save_crop(folder / "pre.png", params, packet, reference, size)
        before = len(params["means"])
        splits = ForkReceipt(additions if arm in SPLIT_ARMS else None, mass)
        strategy._apply_refinement(params, optimizers, state, FIRST_EVENT, scene=splits)
        counts = state["growth_history"][-1]
        actual = splits.actual_split
        if (not np.array_equal(splits.event["eligible_ids"].numpy(), eligible)
                or not np.array_equal(splits.event["selected_split_ids"].numpy(), native)
                or splits.event["selected_duplicate_ids"].numel() != 0
                or counts["split"] != len(actual) or counts["pruned"] != 0
                or len(params["means"]) != before + counts["duplicated"] + len(actual) - counts["pruned"]):
            raise ValueError(f"Fork replay mismatch in {arm}")
        if arm in SPLIT_ARMS and not np.array_equal(np.setdiff1d(actual, native), np.sort(additions)):
            raise ValueError(f"Target parent IDs were not inserted in {arm}")
        np.savez_compressed(folder / "growth_ids.npz", selected=actual, eligible=eligible, native=native,
                            displaced=splits.displaced, native_scores=splits.native_scores)
        updates, snapshots, exposures, camera_digest = [], {}, Counter(), hashlib.sha256()
        branch = arm if arm in ("B", "C", "D", "E") else "A"
        train_seconds = 0.
        for horizon in range(UPDATES + 1):
            if horizon in HORIZONS:
                snapshots[str(horizon)] = {
                    "shared_state_sha256": model_digest(params, optimizers, state),
                    "crop_sha256": save_crop(folder / f"crop_{horizon:04}.png", params, packet, reference, size)}
                if horizon == 0:
                    save_state(folder / "post_event.pt", params, optimizers, state, rng, FIRST_EVENT)
                if horizon and len(params["means"]) != counts["after"]:
                    raise ValueError(f"Gaussian population diverged during {arm} at {horizon}")
                print(f"{arm}: {horizon} continuation updates", flush=True)
            if horizon == UPDATES:
                break
            begin = time.perf_counter()
            row = scheduled[horizon]
            frame = row[branch]
            secondary = row["reserved"] and branch in "CDE"
            role = "supplemental" if secondary else "initial"
            sample = extra_sample(frame) if secondary else fit_sample(frame)
            loss = update(row["step"], params, optimizers, sample, size)
            camera_digest.update(f"{row['step']},{role},{frame}\n".encode())
            exposures[(role, frame)] += 1
            updates.append({"step": row["step"], "role": role, "frame": frame, "loss": loss})
            train_seconds += time.perf_counter() - begin
        csv_rows(folder / "updates.csv", updates)
        save_state(folder / "final.pt", params, optimizers, state, rng, scheduled[-1]["step"])
        write(folder / "receipt.json", {"arm": arm, "pre_state_sha256": pre, "pre_crop_sha256": pre_crop,
                                        "growth": counts, "swaps": len(splits.displaced), "snapshots": snapshots,
                                        "camera_order_sha256": camera_digest.hexdigest(),
                                        "exposures": [{"role": role, "frame": frame, "updates": n}
                                                      for (role, frame), n in sorted(exposures.items())],
                                        "lr_after": optimizers["means"].param_groups[0]["lr"],
                                        "optimizer_steps_after": {key: int(opt.state[params[key]]["step"])
                                                                  if params[key] in opt.state else 0
                                                                  for key, opt in optimizers.items()},
                                        "continuation_updates": len(updates), "initial_updates": sum(
                                            n for (role, _), n in exposures.items() if role == "initial"),
                                        "supplemental_updates": sum(n for (role, _), n in exposures.items()
                                                                    if role == "supplemental"),
                                        "final_gaussians": len(params["means"]), "prefix_seconds": prefix_time,
                                        "continuation_seconds": train_seconds, "wall_seconds": time.perf_counter() - wall,
                                        "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(),
                                        "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved()})
        del params, optimizers, state, sample
    write(out / "training_complete.json", {"arms": list(ARMS), "all_completed": True})


if __name__ == "__main__":
    main()


