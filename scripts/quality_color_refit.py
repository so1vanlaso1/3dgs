"""Optional A07 endpoint experiment. No changes to the frozen 4T training path.

Fit only the view-independent SH coefficient. Return a separate tensor and
diagnostics, leaving the original model and optimizer intact. Only cameras
from the fitting dataset enter the proposal or the acceptance check.
"""

import math
from time import perf_counter

import torch
import torch.nn.functional as F

Y00 = 1 / math.sqrt(4 * math.pi)
MAX_RGB = 8 / 255


def groups(count):
    """Uniformly cover the ordered fitting set without advancing the training RNG."""
    if count < 40:
        raise ValueError("Need at least 40 fitting cameras")
    ids = [(2 * i + 1) * count // 80 for i in range(40)]
    # Interleave two estimation groups and reserve one in five for acceptance.
    return tuple(
        [k for i, k in enumerate(ids) if i % 5 in slots] for slots in ((0, 2), (1, 3), (4,))
    )


def proposal(left, right):
    """Backproject signed RGB residuals with a visibility-normalized DC update.

    Each tuple contains J^T(target - prediction) and J^T 1, for DC Jacobian J.
    Splats require evidence in both groups. Equal group weight prevents one
    close camera from dominating. Keep the smaller agreed correction per channel.
    """

    def estimate(pair):
        residual, mass = pair
        # Require at least one effective pixel of visibility per group.
        return torch.where(mass >= Y00, residual / mass.clamp_min(Y00), 0.0)

    a, b = estimate(left), estimate(right)
    rgb = a.sign() * torch.minimum(a.abs(), b.abs()).clamp_max(MAX_RGB)
    return torch.where(a * b > 0, rgb / Y00, 0.0)


def errors(rgb, ref):
    """MSE and an independent local contrast/structure guard on 8x8 RGB cells."""

    def avg(x):
        return F.avg_pool2d(x.movedim(-1, 1), 8, ceil_mode=True, count_include_pad=False)

    x = rgb.clamp(0, 1)
    residual = x - ref
    var_err = (avg(residual.square()) - avg(residual).square()).clamp_min(0)
    power = (avg(x.square() + ref.square()) - avg(x).square() - avg(ref).square()).clamp_min(0)
    return torch.stack((residual.square().mean(), (var_err / (power + 0.03**2)).mean()))


def choose(scores):
    """Require lower mean MSE, a majority of improving views and no structural loss."""
    if scores.shape != (3, 8, 2) or not torch.isfinite(scores).all():
        raise ValueError("Expected finite errors for three settings on eight fitting views")
    mean = scores.mean(dim=1)
    valid = (
        (mean[:, 0] < mean[0, 0])
        & (mean[:, 1] <= mean[0, 1])
        & ((scores[:, :, 0] < scores[0, :, 0]).sum(dim=1) > 4)
    )
    return int(mean[:, 0].masked_fill(~valid, torch.inf).argmin()) if valid.any() else 0


def refit(r, render=None):
    """Call on a loaded EMA endpoint with the fitting-derived near plane already set."""
    if render is None:
        from quality_4o_engine import render

    dc = r.splats["sh0"]
    if (
        dc.ndim != 3
        or dc.shape[1:] != (1, 3)
        or dc.dtype != torch.float32
        or not dc.is_leaf
        or torch.is_inference_mode_enabled()
    ):
        raise ValueError("Expected a mutable FP32 SH DC parameter outside inference mode")
    if dc.is_cuda:
        torch.cuda.synchronize(dc.device)
    start = perf_counter()
    left, right, guard = groups(len(r.trainset))
    params = list(r.splats.values())
    flags = [p.requires_grad for p in params]
    original = dc.detach().clone()
    strategy = r.cfg.strategy
    absgrad = strategy.absgrad

    def view(i):
        data = r.trainset[i]
        if (
            int(data["image_id"]) != i
            or "mask" in data
            or "exposure" in data
            or data["image"].dtype != torch.uint8
        ):
            raise ValueError("Expected ordered uint8 fitting images without mask or exposure")
        sample = {k: data[k].to(dc.device) for k in ("image", "K", "camtoworld")}
        sample["image_id"] = i
        rgb = render(r, sample)
        target = sample["image"][None].float() / 255
        if rgb.shape != target.shape:
            raise ValueError("Fitting render and target shape differ")
        return rgb, target

    @torch.enable_grad()
    def accumulate(ids):
        residual, mass = torch.zeros_like(dc), torch.zeros_like(dc)
        for i in ids:
            rgb, target = view(i)
            # Use two vector-Jacobian products on the same render. No Adam state.
            residual.add_(torch.autograd.grad(rgb, dc, target - rgb.detach(), retain_graph=True)[0])
            mass.add_(torch.autograd.grad(rgb, dc, torch.ones_like(rgb))[0])
            del rgb
        if not torch.isfinite(residual).all() or not torch.isfinite(mass).all():
            raise FloatingPointError("Nonfinite DC evidence")
        return residual, mass

    try:
        strategy.absgrad = False
        for p in params:
            p.requires_grad_(p is dc)
        delta = proposal(accumulate(left), accumulate(right))
        scores = []
        scales = (0.0, 0.5, 1.0)
        with torch.no_grad():
            for scale in scales:
                dc.copy_(original).add_(delta, alpha=scale)
                scores.append(torch.stack([errors(*view(i)) for i in guard]))
            scores = torch.stack(scores).cpu()
            selected = choose(scores)
            result = original + scales[selected] * delta
            fraction = (delta != 0).any(-1).float().mean().item()
    finally:
        with torch.no_grad():
            dc.copy_(original)
        for p, flag in zip(params, flags, strict=True):
            p.requires_grad_(flag)
        strategy.absgrad = absgrad
    if dc.is_cuda:
        torch.cuda.synchronize(dc.device)
    return result, {
        "seconds": perf_counter() - start,
        "fit_groups": [left, right],
        "check_cameras": guard,
        "scales": list(scales),
        "check_mse_structure": scores.tolist(),
        "proposed_fraction": fraction,
        "accepted_scale": scales[selected],
    }
