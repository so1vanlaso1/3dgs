"""Start the booth Stage 3 with a wide-only native A05-Abs cap probe."""

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import time

from fused_ssim import fused_ssim
import numpy as np
import torch

from gsplat import rasterization
from gsplat.strategy import BudgetStrategy
from iphone_rescan_a05 import RATES, load_scan, render_state
from register_split_or_rescan_stage2 import STAGE1, read, sha, write
from requalify_split_or_rescan_line import OUTPUT as QUALIFICATION
from stray_painter import camera_arrays, tensor
from stray_quality_bootstrap import seed_tiles


SEED = 43
COUNT = 120_000
CAP = 125_000
SCHEDULE_END = 16_000
FIRST_EVENT = 600
OUTPUT = QUALIFICATION.with_name("stage3_cap_probe_20261130")


class GrowthReceipt:
    def on_growth_selection(self, step, target, candidates, score, duplicated, split):
        self.event = {"step": step, "target": target, "eligible_ids": candidates.cpu(),
                      "selected_split_ids": split.nonzero().flatten().cpu(),
                      "selected_duplicate_ids": duplicated.nonzero().flatten().cpu()}

    def on_duplicate(self, selected):
        pass

    def on_split(self, selected, rest):
        pass

    def on_remove(self, mask):
        pass


def optimizers_for(params):
    return {key: torch.optim.Adam([params[key]], lr=rate, eps=1e-15, fused=True)
            for key, rate in RATES.items()}


def init_gaussians(rng):
    area, init = seed_tiles(STAGE1 / "geometry", COUNT, rng)
    tangent = .65 * math.sqrt(area / COUNT)
    normal = min(.002, .15 * tangent)
    scales = np.broadcast_to([tangent, tangent, normal], (COUNT, 3)) * init["relative_spacing"].clip(.55, 1.2)[:, None]
    return torch.nn.ParameterDict({
        "means": tensor(init["points"]),
        "quats": tensor(init["quats"]),
        "scales": tensor(np.log(scales)),
        "opacities": torch.full((COUNT,), math.log(.3 / .7), device="cuda"),
        "sh0": ((tensor(init["rgb"]) - .5) / .28209479177387814)[:, None],
        "shN": torch.zeros((COUNT, 15, 3), device="cuda"),
    })


def model_digest(params, optimizers, state):
    import hashlib
    digest = hashlib.sha256()

    def add(name, value):
        digest.update(str(name).encode())
        if isinstance(value, torch.Tensor):
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(value, dict):
            for key, item in value.items():
                add(key, item)
        elif isinstance(value, (tuple, list)):
            for i, item in enumerate(value):
                add(i, item)
        else:
            digest.update(repr(value).encode())

    add("gaussians", params.state_dict())
    add("optimizers", {key: opt.state_dict() for key, opt in optimizers.items()})
    add("strategy", state)
    return digest.hexdigest()


def apply_event(strategy, params, optimizers, state):
    receipt = GrowthReceipt()
    strategy._apply_refinement(params, optimizers, state, FIRST_EVENT, scene=receipt)
    return receipt.event, model_digest(params, optimizers, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    out = parser.parse_args().output
    handoff_path = QUALIFICATION / "qualified_cameras.json"
    handoff = read(handoff_path)
    if handoff["stage3_booth_gate"] != "PASS":
        raise ValueError("The booth cameras have not passed requalification")
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    size, images, cameras, _ = load_scan(STAGE1, load_mesh=False)
    views, ks, _ = camera_arrays(cameras, size)
    fit = cameras["fit"]
    center = cameras["positions_m"][fit]
    scene_scale = float(1.1 * np.linalg.norm(center - center.mean(axis=0), axis=1).max())
    sequence = np.concatenate([rng.permutation(fit) for _ in range(math.ceil(SCHEDULE_END / len(fit)))])[:SCHEDULE_END]
    params = init_gaussians(rng)
    strategy = BudgetStrategy(cap_max=CAP, absgrad=True, grow_grad2d=.0008, refine_stop_iter=SCHEDULE_END,
                              reset_every=6000, edge_weight=.25, split_mode="long_axis", clone_policy="split")
    optimizers = optimizers_for(params)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale)
    np.save(out / "training_sequence.npy", sequence)
    config = {"status": "development probe", "seed": SEED, "rgb_size": list(size),
              "objective": "0.8 RGB L1 + 0.2 DSSIM", "learning_rates": RATES,
              "stage2_gate_sha256": sha(handoff_path), "strategy": asdict(strategy),
              "scheduled_updates": SCHEDULE_END, "probe_updates": FIRST_EVENT + 1,
              "fit_frames": len(fit), "initial_gaussians": COUNT, "gpu": torch.cuda.get_device_name(),
              "torch": torch.__version__, "training_script_sha256": sha(Path(__file__)),
              "training_sequence_sha256": sha(out / "training_sequence.npy"),
              "stage1_split_sha256": sha(STAGE1 / "splits/frame_split.json")}
    write(out / "protocol.json", config)
    print(f"Start {COUNT:,} Gaussians, {CAP:,} cap, {size}, {len(fit)} initial fit views.", flush=True)
    start = time.perf_counter()
    for step, frame in enumerate(sequence[:FIRST_EVENT + 1]):
        optimizers["means"].param_groups[0]["lr"] = RATES["means"] * .01 ** (step / (SCHEDULE_END - 1))
        pred, _, info = rasterization(*render_state(params), views[frame][None], ks[frame][None], *size,
                                      sh_degree=0, packed=True, near_plane=.05, far_plane=20., absgrad=True)
        rgb = images[frame][None].float() / 255.
        strategy.step_pre_backward(params, optimizers, state, step, info)
        strategy.observe_image(params, state, step, info, pred, rgb)
        l1 = (pred - rgb).abs().mean()
        ssim = fused_ssim(pred.permute(0, 3, 1, 2).contiguous(),
                          rgb.permute(0, 3, 1, 2).contiguous(), padding="valid")
        loss = .8 * l1 + .2 * (1 - ssim)
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step < FIRST_EVENT:
            strategy.step_post_backward(params, optimizers, state, step, info, packed=True)
        else:
            strategy._update_state(params, state, info, packed=True)
        if (step + 1) % 100 == 0:
            print(f"{step + 1} updates, loss {float(loss.detach()):.5f}", flush=True)
    del pred, info, rgb, l1, ssim
    pre_event = out / "before_first_refinement.pt"
    torch.save({"step": FIRST_EVENT, "params": params.state_dict(), "strategy": state,
                "optimizers": {key: opt.state_dict() for key, opt in optimizers.items()},
                "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                "numpy_rng": rng.bit_generator.state, "camera_cursor": FIRST_EVENT + 1}, pre_event)
    original_event, original_hash = apply_event(strategy, params, optimizers, state)
    growth = state["growth_history"][-1]
    saved = torch.load(pre_event, map_location="cpu", weights_only=True)
    replay_params = torch.nn.ParameterDict({name: value.cuda() for name, value in saved["params"].items()})
    replay_optimizers = optimizers_for(replay_params)
    for key, opt in replay_optimizers.items():
        opt.load_state_dict(saved["optimizers"][key])
    replay_state = {key: value.cuda() if torch.is_tensor(value) else value
                    for key, value in saved["strategy"].items()}
    torch.set_rng_state(saved["cpu_rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"])
    rng.bit_generator.state = saved["numpy_rng"]
    replay_event, replay_hash = apply_event(strategy, replay_params, replay_optimizers, replay_state)
    matches = original_hash == replay_hash and all(
        torch.equal(value, replay_event[key]) if torch.is_tensor(value) else value == replay_event[key]
        for key, value in original_event.items())
    np.savez_compressed(out / "growth_ids.npz", **{key: value.numpy() for key, value in original_event.items()
                                                if torch.is_tensor(value)})
    write(out / "summary.json", {"growth": growth, "native_event_replay_exact": matches,
                                 "post_event_state_sha256": original_hash, "replay_state_sha256": replay_hash,
                                 "binding_positive_slots": 0 < growth["added"] < growth["eligible"],
                                 "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(),
                                 "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(),
                                 "elapsed_seconds": time.perf_counter() - start, "pre_event_sha256": sha(pre_event)})
    print(f"Growth {growth}; exact one-event replay {matches}", flush=True)
    if not matches:
        raise ValueError("The native event diverged after restoring its pre-event state")


if __name__ == "__main__":
    main()
