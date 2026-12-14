"""Stage 4M-B. Render frozen fitting views, replay gradients on private Adam states."""

import math
from statistics import mean

import quality_4l_engine as l
from quality_4l_engine import a, e

STATES = {
    "bicycle": {
        19178: "074e7b1a6032ab40471aaf307cb4a946042c8f4725461d73f4a5fe7cb82dd0a8",
        24000: "d58f1e9e37e59b753313bb9343c971ed6c3c034edd0b0176848fdc6e7397df33",
    },
    "garden": {
        19178: "0d77928c8ee5896712852f6304d256fb2002b7979c25f2577cdc8ed49d07e436",
        24000: "9a82c18cb2d301213ae3c8525c9b7471f25a8500b23d3c638405da6b395f1da2",
    },
}
GROUPS = ("means", "scales", "quats", "opacities", "sh0", "shN")
PAIRS = 12
LIMITS = {
    "rgb_mae": 1e-6,
    "loss_abs": 1e-6,
    "gradient_rel": 0.003,
    "parameter_abs": 1e-5,
    "moment_rel": 1e-5,
}


def relative(x, y):
    import torch

    norm = torch.linalg.vector_norm
    return (norm(x - y) / norm(x).clamp_min(1e-12)).item()


def render(r, data, i, packed):
    import torch

    r.cfg.packed = packed
    r.splats.zero_grad(set_to_none=True)
    try:
        timer = l.Timer()
        loss, rgb, info = a.s.g.compute(r, data, i, fast=True, stats=False, mark=timer)
        if not packed:
            # Culled rows have zero image contribution. Include the cost of
            # explicitly zeroing their SH gradients in the dense alternative.
            culled = ~(info["radii"] > 0).all(dim=-1).reshape(-1, 1, 1)
            for name in ("sh0", "shN"):
                r.splats[name].grad.masked_fill_(culled, 0)
            timer("mask_backward")
        torch.cuda.synchronize()
        times = timer.result()
        backward = sum(v for k, v in times.items() if k.endswith("backward_ms"))
        return (
            {
                "forward_ms": times["forward_ms"],
                "backward_ms": backward,
                "blend_ms": times["blend_backward_ms"],
                "total_ms": sum(times.values()),
                "intersections": info["flatten_ids"].numel(),
            },
            loss,
            rgb,
            {k: p.grad for k, p in r.splats.items()},
        )
    finally:
        r.cfg.packed = True


class Scratch:
    def __init__(self, r, mode):
        import torch

        self.mode = mode
        self.opts = {}
        self.params = {}
        self.steps = {}
        for key in GROUPS:
            orig = r.splats[key]
            p = torch.nn.Parameter(orig.detach().clone().contiguous())
            opt = r.optimizers[key]
            g = opt.param_groups[0]
            if (
                p.dtype != torch.float32
                or g["betas"] != (0.9, 0.999)
                or g["weight_decay"]
                or g["amsgrad"]
                or g["maximize"]
                or not g["fused"]
            ):
                raise ValueError("Unexpected Adam settings")
            scratch = torch.optim.Adam(
                [p],
                lr=g["lr"],
                eps=g["eps"],
                betas=g["betas"],
                fused=mode != "foreach",
                foreach=mode == "foreach",
            )
            state = scratch.state[p]
            for name, t in opt.state[orig].items():
                state[name] = t.detach().clone().contiguous()
            self.steps[key] = int(state["step"].item())
            if mode == "foreach":
                state["step"] = state["step"].cpu()
            self.opts[key] = scratch
            self.params[key] = p

    def apply(self, r, grad, i):
        import torch

        pos, other = l.rates(i)
        timer = l.Timer()
        with torch.no_grad():
            for k, p in self.params.items():
                lr = r.base_lr[k] * (pos if k == "means" else other)
                opt = self.opts[k]
                group = opt.param_groups[0]
                group["lr"] = lr
                self.steps[k] += 1
                if self.mode == "triton":
                    from quality_4m_triton import update

                    state = opt.state[p]
                    state["step"].add_(1)
                    update(p, grad[k], state, self.steps[k], lr, group["eps"])
                else:
                    p.grad = grad[k]
                    opt.step()
                    p.grad = None
                timer(k)
        torch.cuda.synchronize()
        times = timer.result()
        return dict(
            adam_ms=sum(times.values()),
            shN_ms=times["shN_ms"],
            **{"adam_" + k + "_ms": times[k + "_ms"] for k in GROUPS},
        )


def differences(ref, cand):
    result = {}
    moments = []
    params = []
    for k, p in ref.params.items():
        q = cand.params[k]
        x = ref.opts[k].state[p]
        y = cand.opts[k].state[q]
        if x["step"].item() != y["step"].item():
            raise ValueError("Adam clock mismatch")
        delta = (p.detach() - q.detach()).abs().max().item()
        result[k + "_abs"] = delta
        params.append(delta)
        for t in ("exp_avg", "exp_avg_sq"):
            result[k + "_" + t] = relative(x[t], y[t])
            moments.append(result[k + "_" + t])
    return dict(**result, parameter_abs=max(params), moment_rel=max(moments))


def sample(r, n, enable_triton=True):
    import torch

    before = a.s.fingerprint(r.splats)
    modes = ["fused", "foreach"]
    reason = None
    data = r.trainset[r.order[n]]
    render(r, data, n, False)
    warm = render(r, data, n, True)[-1]
    for m in modes:
        Scratch(r, m).apply(r, warm, n)
    if enable_triton:
        try:
            Scratch(r, "triton").apply(r, warm, n)
        except Exception as err:  # noqa: BLE001 - isolate optional compiler failures
            # Optional JIT backends have their own compiler exception classes.
            # Keep driver errors fatal if the CUDA context is no longer usable.
            torch.cuda.synchronize()
            reason = type(err).__name__
            print("Optional Triton unavailable", reason, str(err)[:240], flush=True)
        else:
            modes.append("triton")
    del warm
    scratches = {m: Scratch(r, m) for m in modes}
    rows = []
    for u in range(PAIRS):
        i = n + u
        idx = r.order[i]
        data = r.trainset[idx]
        r.check_camera(i, int(data["image_id"]))
        order = (True, False) if u % 2 == 0 else (False, True)
        renders = {p: render(r, data, i, p) for p in order}
        rt, loss, image, grads = renders[True]
        ct, other, alt, altgrad = renders[False]
        # Repeat the reference outside the timed pair to quantify the noise
        # floor of reductions when the alternative gradient disagrees.
        repeated = render(r, data, i, True)[-1]
        noise = {"repeat_" + k + "_rel": relative(grads[k], repeated[k]) for k in GROUPS}
        del repeated
        err = {k + "_rel": relative(grads[k], altgrad[k]) for k in GROUPS}
        norms = {k + "_norm": torch.linalg.vector_norm(grads[k]).item() for k in GROUPS}
        absolute = {k + "_abs": (grads[k] - altgrad[k]).abs().max().item() for k in GROUPS}
        common = {"step": i, "camera": idx}
        rows.append(
            dict(
                **common,
                kind="render",
                variant="unpacked",
                first=not order[0],
                **{"ref_" + k: v for k, v in rt.items()},
                **ct,
                rgb_mae=(image - alt).abs().mean().item(),
                loss_abs=abs(loss.item() - other.item()),
                gradient_rel=max(err.values()),
                **noise,
                **err,
                **norms,
                **absolute,
            )
        )
        # Reverse each pair and rotate triples so all positions occur equally.
        offset = (u // 2) % len(modes)
        sequence = modes[offset:] + modes[:offset]
        if u % 2:
            sequence.reverse()
        times = {m: scratches[m].apply(r, grads, i) for m in sequence}
        for m in modes[1:]:
            rows.append(
                dict(
                    **common,
                    kind="adam",
                    variant=m,
                    first=sequence.index(m) < sequence.index("fused"),
                    **{"ref_" + k: v for k, v in times["fused"].items()},
                    **times[m],
                    **differences(scratches["fused"], scratches[m]),
                )
            )
        del renders, grads, altgrad
    r.splats.zero_grad(set_to_none=True)
    if before != a.s.fingerprint(r.splats):
        raise ValueError("Benchmark changed the frozen weights")
    for row in rows:
        # A failed candidate must not prevent the unrelated training arms.
        invalid = [k for k, v in row.items() if isinstance(v, float) and not math.isfinite(v)]
        row["nonfinite"] = ",".join(invalid)
        for key in invalid:
            row[key] = None
    return {"rows": rows, "fingerprint": before, "triton_unavailable": reason}


def benchmark(r, path, n, band):
    e.restore(r, path, n)
    r.cfg.near_plane = band
    return sample(r, n)


def summarize(rows, order, n):
    variants = {x["variant"] for x in rows}
    if variants not in ({"unpacked", "foreach"}, {"unpacked", "foreach", "triton"}):
        raise ValueError("Incomplete benchmark")
    out = []
    for m in sorted(variants):
        pairs = [x for x in rows if x["variant"] == m]
        if (
            [(x["step"], x["camera"]) for x in pairs]
            != [(i, order[i]) for i in range(n, n + PAIRS)]
            or sum(x["first"] for x in pairs) != PAIRS // 2
            or any(not math.isfinite(v) for x in pairs for v in x.values() if isinstance(v, float))
        ):
            raise ValueError("Invalid camera pairs or non-finite diagnostics")
        render = m == "unpacked"
        criteria = (
            ("rgb_mae", "loss_abs", "gradient_rel") if render else ("parameter_abs", "moment_rel")
        )
        metrics = (
            ("total_ms", "forward_ms", "backward_ms", "blend_ms")
            if render
            else ("adam_ms", "shN_ms")
        )
        worst = {k: max((x[k] for x in pairs if x[k] is not None), default=None) for k in criteria}
        correct = not any(x.get("nonfinite") for x in pairs) and all(
            worst[k] is not None and worst[k] <= LIMITS[k] for k in criteria
        )
        times = {}
        for k in metrics:
            for pre in ("ref_", ""):
                times[pre + k] = mean(x[pre + k] for x in pairs)
                if times[pre + k] <= 0:
                    raise ValueError("Invalid timing")
            times[k + "_speedup"] = times["ref_" + k] / times[k]
        key = metrics[0]
        wins = sum(x[key] < x["ref_" + key] for x in pairs)
        out.append(
            dict(
                variant=m,
                pairs=len(pairs),
                correct=correct,
                wins=wins,
                promising=correct and wins >= 9 and times[key + "_speedup"] >= 1.05,
                **worst,
                **times,
            )
        )
    return out
