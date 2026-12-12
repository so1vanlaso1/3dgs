"""Bonsai only. The old runners and the CUDA extension remain unchanged."""

import a07_stage3e as e
from a07_stage3e import START, c, d, stage

FORK = stage.FORK


def prepare(root, plan):
    return e.probe.bridge_runner(root, plan["source"])


def load_prefix(runner, sched):
    runner.fork_path = c.prior.PREFIX / "fork.pt"
    runner.prepare_fork([sched])
    runner.restore_random_state()
    s = runner.cfg.strategy
    s.absgrad = True
    if (
        runner.growth
        or runner.resets
        or s.refine_scale2d_stop_iter
        or s.refine_stop_iter != START
        or s.refine_every != 100
        or s.score_every != 10
        or not s.absgrad
        or not runner.cfg.packed
    ):
        raise ValueError("Expected the registered A3 prune-only bridge")


def compute(
    r, data, step, phase=-1, *, stats=False, absolute=False, mark=None, reference=False, fast=False
):
    """For the reference only, select the identical loss pixels AFTER native rendering."""
    import torch

    from gsplat.losses import l1_loss, ssim_loss

    if "exposure" in data or "mask" in data or (stats and phase != -1 and step % 10 == 0):
        raise ValueError("Scoring requires an unmasked full view")
    strategy = r.cfg.strategy
    strategy.absgrad = stats or absolute
    mark = mark or (lambda key: None)
    k, image = (data["K"], data["image"]) if phase < 0 else d.phase_camera(data, phase)
    if reference:
        k = data["K"]
    h, w = (data["image"] if reference else image).shape[:2]
    target = image[None].to(r.device, non_blocking=True).float().div_(255)
    pose = data["camtoworld"][None].to(r.device, non_blocking=True)
    k = k[None].to(r.device, non_blocking=True)
    mark("input")
    rgb, _, info = r.stage.render(
        r.scene.id,
        camtoworlds=pose,
        Ks=k,
        width=w,
        height=h,
        sh_degree=min(3, step // r.cfg.sh_degree_interval),
        eps2d=0.3 if phase < 0 or reference else 0.075,
        near_plane=r.cfg.near_plane,
        far_plane=r.cfg.far_plane,
    )
    if reference and phase >= 0:
        rgb = rgb[:, phase // 2 :: 2, phase % 2 :: 2]
    mark("forward")
    if stats:
        observe(r, step, info, rgb, target, int(data["image_id"]), fast)
    mark("attribution")
    loss = torch.lerp(
        l1_loss(rgb, target).mean(),
        ssim_loss(rgb.movedim(3, 1), target.movedim(3, 1)),
        r.cfg.ssim_lambda,
    )
    mark("loss")
    if getattr(mark, "timing", False):
        rgb.register_hook(lambda grad: mark("loss_backward"))
        info["means2d"].register_hook(lambda grad: mark("blend_backward"))
    loss.backward()
    mark("other_backward")
    if stats:
        strategy._update_state(r.splats, r.strategy_state, info, packed=True)
    mark("statistics")
    return loss.detach(), rgb.detach(), info


def reduce_view(state, ids, weights, errors, edges, packed, threshold, recycling):
    """Fixed-size reductions. Padded entries carry zero mass, no boolean compaction."""
    import torch

    if not packed.numel():
        return
    valid = (ids >= 0) & torch.isfinite(weights) & (weights > 0)
    w = weights.masked_fill(~valid, 0.0)
    index = ids.clamp_min(0).reshape(-1).long()
    # Each Gaussian occurs at most once in the packed projection of one view.
    # Scatter into global slots so the accumulated state has stable row IDs.
    dest = packed[index].long()
    n = len(state["error_mass"])

    def reduce(values):
        return w.new_zeros(n).scatter_add_(0, dest, values.reshape(-1))

    mass = reduce(w)
    residual = reduce(w * errors.unsqueeze(-1))
    edge = reduce(w * edges.unsqueeze(-1))
    overlap = reduce(w * (w < w.amax(-1, keepdim=True)))
    visible = mass > 0
    denom = mass.clamp_min(1e-12)
    avg = residual / denom
    high = visible & (avg >= threshold)
    state["error_mass"].add_(residual)
    state["edge_mass"].add_(edge)
    state["score_count"].add_(visible)
    state["allocation_views"].add_(visible)
    state["allocation_high_views"].add_(high)
    state["allocation_residual"].add_(avg * high)
    state["allocation_overlap"].add_(overlap / denom)
    edge_max = state["allocation_edge"]
    torch.maximum(edge_max, edge / denom, out=edge_max)
    if recycling:
        state["recycle_views"].add_(visible)
        coverage = state["recycle_coverage"]
        torch.maximum(coverage, mass / errors.numel(), out=coverage)


def observe(r, step, info, rgb, target, camera, fast):
    import torch
    import torch.nn.functional as F

    from gsplat.strategy.budget import rasterize_top_contributing_gaussian_ids

    s, state = r.cfg.strategy, r.strategy_state
    # Keep the original initialization, reset, repeated-camera and non-score paths.
    recycle = step > s.recycle_start_iter - s.refine_every
    if (
        not fast
        or step < s.refine_start_iter
        or step % s.score_every
        or step % s.reset_every == 0
        or state["initial_count"] is None
        or camera in state["allocation_seen"]
        or (recycle and camera in state["recycle_seen"])
    ):
        s.observe_image(r.splats, state, step, info, rgb, target, camera_ids=[camera])
        return
    if (
        len(rgb) != 1
        or info["gaussian_ids"] is None
        or not s.tracks_allocation
        or s.fallback_rank != "off"
        or not s.recycle_fraction
        or s.split_probe_pixels
    ):
        raise ValueError("Only the registered A06 scoring configuration is supported")
    with torch.no_grad():
        ids, weights = rasterize_top_contributing_gaussian_ids(
            means2d=info["means2d"].detach(),
            conics=info["conics"].detach(),
            opacities=info["opacities"].detach(),
            tile_offsets=info["isect_offsets"],
            flatten_ids=info["flatten_ids"],
            image_width=info["width"],
            image_height=info["height"],
            tile_size=info["tile_size"],
            num_depth_samples=s.top_contributors,
        )
        errors = (rgb - target).abs().mean(-1)
        gray = target.mean(-1).unsqueeze(1)
        kernel = gray.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]])[None, None]
        edges = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), kernel).abs()[:, 0]
        reduce_view(
            state, ids, weights, errors, edges, info["gaussian_ids"], s.multiview_min_error, recycle
        )
        state["allocation_seen"].add(camera)
        if recycle:
            state["recycle_seen"].add(camera)
