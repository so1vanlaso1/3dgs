"""4V. Separate foreground recovery during fitting from the final visibility rule."""

import math
from time import perf_counter

from quality_4t_engine import FEATURE_START, START

TRACKS = ("budget", "recover")
FIXED = ("band", "three_quarters", "half", "native")
RENDERS = (*FIXED, "filter")
POLICIES = (*RENDERS, "select", "adaptive")
PRIMARY = "recover_adaptive"
RESERVE = 8.0


def schedule(old, budget):
    """Use only archived clocks. The terminal taper moves with the new horizon."""
    end = old["updates"]
    anchor = next(x["cumulative"] for x in old["blocks"] if x["end"] == FEATURE_START)
    if not START < FEATURE_START < end or not 0 < anchor < old["seconds"] < math.inf:
        raise ValueError("Invalid 4U timing anchor")
    slope = (old["seconds"] - anchor) / (end - FEATURE_START)
    steps = math.floor((budget - RESERVE - anchor) / (100 * slope))
    limit = min(end, FEATURE_START + 100 * steps)
    if limit <= FEATURE_START or (limit - START) % 2:
        raise ValueError("Insufficient budget for a paired 4V suffix")
    return {
        "end": limit,
        "reuse": limit == end,
        "seconds_per_step": slope,
        "budget": budget,
        "projected": anchor + (limit - FEATURE_START) * slope,
        "reserve": RESERVE,
    }


def planes(band):
    if not 0.02 < band < math.inf:
        raise ValueError("Invalid fitted plane")
    return {
        "band": band,
        "three_quarters": 0.75 * band,
        "half": band / 2,
        "native": 0.01,
        "filter": band / 2,
    }


def training_parent(shared, track):
    """Only the post-fork training plane changes. Keep the source receipt intact."""
    if track not in TRACKS:
        raise ValueError(track)
    band = shared["identity"]["band"]
    near = band if track == "budget" else planes(band)["half"]
    return dict(shared, identity=dict(shared["identity"], band=near))


def groups(count):
    # All cameras contribute. The opacity proposal never sees a guard target.
    if count < 12:
        raise ValueError("At least 12 fitting views required")
    return list(range(0, count, 3)), [i for i in range(count) if i % 3]


def decision(scores, options):
    """Maximize the weakest leave-one-out gain, penalizing structural damage."""

    def db(a, b):
        return 10 * math.log10(max(a, 1e-12) / max(b, 1e-12))

    base = scores["band"]
    if len(base) < 2 or not options or options[0] != "band":
        raise ValueError("Missing fitting reference")
    utilities = {}
    for name in options:
        rows = scores[name]
        if len(rows) != len(base) or any(
            len(v) != 2 or not all(0 <= x < math.inf for x in v) for v in rows
        ):
            raise ValueError("Missing or invalid guard measurements")
        gains = [db(a[0], b[0]) for a, b in zip(base, rows, strict=True)]
        robust = (math.fsum(gains) - max(gains)) / (len(rows) - 1)
        structure = db(math.fsum(x[1] for x in base), math.fsum(x[1] for x in rows))
        utilities[name] = robust + min(0.0, structure)
    # In insertion order the original plane wins every tie at zero.
    return {"source": max(utilities, key=utilities.get), "utilities": utilities}


def accumulate(peaks, ids, depths, evidence, band):
    """Credit only near admissions. Protect rows that matter from other distances."""
    import torch

    signed, _, mass = evidence.unbind(-1)
    near = depths < band
    # A single packed camera contributes at most one projection per Gaussian.
    votes = torch.stack(
        (signed.clamp_min(0) * near, (-signed).clamp_min(0) * near, mass * (~near)), dim=-1
    )
    peaks[ids] = torch.maximum(peaks[ids], votes)


def attenuate(logits, peaks):
    """Static change in opacity. Positive evidence and far coverage resist suppression."""
    import torch

    if peaks.shape != (logits.numel(), 3) or not torch.isfinite(peaks).all() or (peaks < 0).any():
        raise ValueError("Invalid visibility evidence")
    good, bad, far = peaks.unbind(-1)
    support = good + far
    retain = (support / (support + bad).clamp_min(1e-20)).view_as(logits)
    candidate = torch.logit((logits.sigmoid() * retain).clamp(1e-8, 1 - 1e-7))
    # Preserve untouched rows bit-for-bit, even when their logits are saturated.
    return torch.where((bad > 0).view_as(logits), torch.minimum(logits, candidate), logits)


def phase(r, data, index, near):
    from a07_stage3d import phase_camera

    K, image = phase_camera(data, index % 4)
    rgb, _, meta = r.stage.render(
        r.scene.id,
        camtoworlds=data["camtoworld"][None],
        Ks=K[None],
        width=image.shape[1],
        height=image.shape[0],
        sh_degree=3,
        eps2d=0.075,
        near_plane=near,
        far_plane=r.cfg.far_plane,
    )
    if rgb.shape != (1, *image.shape):
        raise ValueError("Phase projection shape mismatch")
    return rgb.clamp(0, 1), image[None].float() / 255, meta


def calibrate(r, cache, band):
    """Use the cached fitting views only. Restore the original opacity on all exits."""
    import torch
    from probe_a07_stage4g import credit
    from quality_color_refit import errors

    param = r.splats["opacities"]

    def clock():
        if param.is_cuda:
            torch.cuda.synchronize(param.device)
        return perf_counter()

    def measure(ids, near):
        values = []
        for i in ids:
            x, y, _ = phase(r, cache[i], i, near)
            values.append(errors(x, y))
        return torch.stack(values).cpu().tolist()

    with torch.no_grad():
        start = clock()
        if len(cache) != len(r.trainset) or any(
            d["image_id"] != i or d["image"].dtype != torch.uint8 for i, d in enumerate(cache)
        ):
            raise ValueError("Expected ordered uint8 fitting views")
        proposal, guard = groups(len(cache))
        near = planes(band)
        scores = {n: measure(guard, near[n]) for n in FIXED}
        select = decision(scores, FIXED)
        select_seconds = clock() - start

        start = clock()
        peaks = param.new_zeros((param.numel(), 3))
        for i in proposal:
            clipped, target, _ = phase(r, cache[i], i, band)
            opened, _, meta = phase(r, cache[i], i, near["half"])
            old = (clipped - target).square().mean(-1)
            new = (opened - target).square().mean(-1)
            gain = (old - new) / old.mean().clamp_min(1 / 255**2)
            evidence = credit(meta, gain)
            accumulate(peaks, meta["gaussian_ids"].long(), meta["depths"], evidence, band)
        corrected = attenuate(param, peaks)
        if not torch.isfinite(corrected).all():
            raise ValueError("Invalid filtered opacity")
        counts = (peaks > 0).sum(0).tolist()
        changed = int((corrected < param).sum())
        filter_seconds = clock() - start

        start = clock()
        if changed:
            original = param.detach().clone()
            try:
                param.copy_(corrected)
                scores["filter"] = measure(guard, near["filter"])
            finally:
                param.copy_(original)
        else:
            scores["filter"] = scores["half"]
        adaptive = decision(scores, RENDERS)
        extra_seconds = clock() - start
    return corrected, {
        "proposal": proposal,
        "guard": guard,
        "planes": near,
        "scores": scores,
        "select": select,
        "adaptive": adaptive,
        "counts": counts,
        "changed": changed,
        "select_seconds": select_seconds,
        "filter_seconds": filter_seconds,
        "extra_seconds": extra_seconds,
    }


def validate(info, count, band, population):
    proposal, guard = groups(count)
    scores = info["scores"]
    counts = info["counts"]
    if (
        info["proposal"] != proposal
        or info["guard"] != guard
        or info["planes"] != planes(band)
        or set(scores) != set(RENDERS)
        or len(scores["band"]) != len(guard)
        or info["select"] != decision(scores, FIXED)
        or info["adaptive"] != decision(scores, RENDERS)
        or len(counts) != 3
        or not all(0 <= n <= population for n in counts)
        or not 0 <= info["changed"] <= counts[1]
        or (not info["changed"] and scores["filter"] != scores["half"])
        or not all(0 < info[k + "_seconds"] < math.inf for k in ("select", "filter", "extra"))
    ):
        raise ValueError("Invalid foreground policy evidence")


def variants(info):
    """Return physical render source and fully charged incremental cost per policy."""
    select = info["select_seconds"]
    adjust = info["filter_seconds"]
    return {
        **{n: (n, 0.0) for n in FIXED},
        "filter": ("filter" if info["changed"] else "half", adjust),
        "select": (info["select"]["source"], select),
        "adaptive": (info["adaptive"]["source"], select + adjust + info["extra_seconds"]),
    }
