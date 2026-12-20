"""Exactly the closeout prefix, then the inherited common and short-tail operations."""

import math
import shutil
from pathlib import Path
from statistics import mean
from time import perf_counter as clock
from unittest.mock import patch

import quality_4aa_engine as aa
import quality_4s_engine as seeds
import torch
from core import (
    CORE,
    PIN,
    ROOT,
    cameras,
    directory,
    inputs,
    key,
    load,
    need,
    sha,
    task,
    write,
)
from quality_4aa_engine import t
from quality_4ac_official import a, full_split, o
from quality_4ac_official import x as calibration


def sync():
    torch.cuda.synchronize()
    return clock()


def init(job, p):
    s, i, m = job["scene"], job["seed"], job["method"]
    proto = "official" if job["protocol"] in ("official", "mesh", "closeout") else "dev"
    a.stage.A06_ARCHIVE = inputs(s)
    spec = dict(
        PIN["jobs"][s],
        data=str(inputs(s) / s),
        config=str(ROOT / "scripts/a07_quality_config.json"),
    )
    arm = "a0" if m == "control" else "uniform"
    start = sync()
    r = a.runner(p, spec, s, arm) if i == 42 else seeds.runner(p, spec, s, arm, i)
    names = list(r.parser.image_names)
    split_ = cameras(s, proto)
    if proto == "official":
        full_split(r, split_)
    need([names[k] for k in r.trainset.indices] == split_["train"], "train cameras")
    need(
        [names[k] for k in r.valset.indices]
        == split_.get("development", split_["test"]),
        "eval cameras",
    )
    need(r.camera_sha == seeds.order_hash(r.order), "camera clock")
    ident = {
        "scene": s,
        "seed": i,
        "initial": a.s.fingerprint(r.splats),
        "order": r.camera_sha,
        "device": job["device"],
        "protocol": proto,
        "scene_scale": float(r.scene_scale),
        "transform": r.parser.transform.tolist(),
    }
    ident["initialization_s"] = sync() - start
    tick = sync()
    ident["band"] = a.g.probe.fitting_band(r)
    ident["fit_s"] = sync() - tick
    ident["groups"] = {
        k: {
            "lr": r.base_lr[k],
            "eps": opt.param_groups[0]["eps"],
            "betas": opt.param_groups[0]["betas"],
        }
        for k, opt in r.optimizers.items()
    }
    write(
        p / "cameras.json",
        {
            name: {
                "pose": r.parser.camtoworlds[idx].tolist(),
                "intrinsics": r.parser.Ks_dict[r.parser.camera_ids[idx]].tolist(),
            }
            for idx, name in enumerate(names)
        },
    )
    for peer in ("DRGS", "control"):
        partner = directory(task(job["protocol"], s, i, peer)) / "fit"
        if partner != p and (partner / "complete.json").is_file():
            other = load(partner / "fit.json")["identity"]
            load_pair(r, {"identity": other}, ident)
            need(
                sha(partner / "cameras.json") == sha(p / "cameras.json"),
                "internal calibration mismatch",
            )
    write(p / "identity.json", ident)
    write(p / "active_split.json", split_)
    write(p / "camera_order.json", r.order)
    return r, ident


def check_model(model, updates):
    need(
        model["step"] == updates - 1
        and math.isfinite(model["near_plane"])
        and model["near_plane"] > 0,
        "invalid post-update state",
    )
    spl = model["splats"]
    n = len(spl["means"])
    shapes = {
        "means": (n, 3),
        "scales": (n, 3),
        "quats": (n, 4),
        "opacities": (n,),
        "sh0": (n, 1, 3),
        "shN": (n, 15, 3),
    }
    need(set(spl) == set(shapes) and n > 0, "splats")
    for k, x in spl.items():
        need(
            x.shape == shapes[k]
            and x.dtype == torch.float32
            and torch.isfinite(x).all().item(),
            (k, x.shape),
        )
    need(
        (spl["quats"].norm(dim=-1) > 0).all().item()
        and torch.isfinite(spl["scales"].exp()).all().item(),
        "invalid wxyz or log scales",
    )


def apply_model(r, path, n):
    model = torch.load(path, map_location="cpu", weights_only=True)
    check_model(model, n)
    for k, p in r.splats.items():
        p.data = model["splats"][k].to(r.device)
    r.cfg.strategy.absgrad = False
    r.cfg.near_plane = model["near_plane"]
    return r.cfg.near_plane


def load_pair(r, rec, ident):
    other = rec["identity"]
    for k in ("initial", "order", "scene", "device", "band"):
        need(ident[k] == other[k], f"different {k}")
    need(ident["seed"] == other.get("seed", 42), "different seed")


def sample_opt(r, i, fn, events):
    if i % 100 not in (98, 99):
        return fn()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    out = fn()
    end.record()
    events.append((i, start, end))
    return out


def train(job, p, r, ident):
    m, s, i = job["method"], job["scene"], job["seed"]
    control = m == "control"
    end = 30000 if control else 21000
    source = job["source"]
    start = end - job["new_updates"]
    detail = {
        "identity": ident,
        "updates": end,
        "method": m,
        "source": source,
        "states": [],
        "blocks": [],
        "optimizer_samples": [],
        "checkpoint_write_s": 0.0,
        "transfer_s": 0.0,
        "decode_s": 0.0,
        "warmup_s": 0.0,
        "prefix_s": 0.0,
        "conflict": None,
    }
    states = detail["states"]
    curve = job["protocol"] == "dev" and i == 42 and m in ("control", "DRGS")
    events = []

    def save(n, kind, splats, near, elapsed):
        tick = sync()
        f = p / f"{kind}_{n}.pt"
        model = {"step": n - 1, "near_plane": near, "splats": a.s.d.offload(splats)}
        torch.save(model, f)
        states.append(
            {
                "file": f.name,
                "kind": kind,
                "updates": n,
                "seconds": elapsed,
                "near": near,
                "count": len(splats["means"]),
                "checkpoint": sha(f),
            }
        )
        detail["checkpoint_write_s"] += sync() - tick

    if start == end:
        rec = source["record"]
        load_pair(r, rec, ident)
        need(rec["updates"] == end, "archived steps")
        f = p / "reused.pt"
        shutil.copyfile(Path(source["path"]) / "final.pt", f)
        need(sha(f) == rec["checkpoint"], "changed archive")
        near = apply_model(r, f, end)
        need(near == (0.01 if control else ident["band"]), "archive plane")
        states.append(
            {
                "file": f.name,
                "kind": "live" if control else "ema",
                "updates": end,
                "seconds": rec["seconds"],
                "near": near,
                "count": len(r.splats["means"]),
                "checkpoint": rec["checkpoint"],
            }
        )
        detail["fork15"] = rec.get("fork15", rec.get("parent"))
        detail.update(
            training_s=rec["seconds"],
            peak_bytes=rec["peak_bytes"],
            reserved_bytes=None,
            policy=source["policy"],
            history=True,
            conflict=rec.get("conflict_fraction"),
        )
        return detail

    tick = sync()
    a.s.g.compute(r, r.trainset[r.order[0]], 0)
    r.splats.zero_grad(set_to_none=True)
    detail["warmup_s"] = sync() - tick
    tick = sync()
    r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
    detail["decode_s"] = sync() - tick
    torch.cuda.reset_peak_memory_stats()
    cache = None
    if not control:
        cache, detail["transfer_s"] = o.cache_views(r)
    prior = 0 if control else ident["fit_s"] + detail["transfer_s"]

    def fork(n, ema, sec):
        folder = p / str(n)
        tick = sync()
        folder.mkdir()
        o.e.save_fork(r, folder / "fork.pt", n)
        torch.save(a.s.d.offload(ema), folder / "ema.pt")
        if n == 15000:
            detail["fork15"] = sha(folder / "fork.pt")
        write(
            folder / "fork.json",
            {
                "identity": ident,
                "updates": n,
                "seconds": sec,
                "clocks": t.n.clocks(r),
                "checkpoint": sha(folder / "fork.pt"),
                "ema": sha(folder / "ema.pt"),
                "gaussians": len(r.splats["means"]),
            },
        )
        detail["checkpoint_write_s"] += sync() - tick

    # Retain the original ten-update finite check. Pause only at sealed observation boundaries.
    def blocks(r, left, right, base, step):
        records = []
        last = sync()
        for idx in range(left, right):
            loss = step(idx)
            u = idx + 1
            if u % 10:
                continue
            torch.cuda.synchronize()
            need(math.isfinite(loss.item()), u)
            if u % 1000:
                continue
            now = sync()
            base += now - last
            row = {
                "start": u - 1000,
                "end": u,
                "seconds": now - last,
                "cumulative": base,
                "gaussians": len(r.splats["means"]),
                "peak": torch.cuda.max_memory_allocated(),
                "reserved": torch.cuda.max_memory_reserved(),
            }
            records.append(row)
            detail["blocks"].append(row)
            print(u, m, round(base, 3), flush=True)
            if curve and u % 3000 == 0:
                save(u, "live", r.splats.state_dict(), r.cfg.near_plane, base)
            if (u in (14000, 15000) and curve and s in CORE and not control) or (
                u == 15000 and m == "DRGS" and i != 42 and s in ("bicycle", "garden")
            ):
                fork(u, ema, base)
            last = sync()
        return {
            "blocks": records,
            "telemetry": [],
            "seconds": base,
            "peak_bytes": torch.cuda.max_memory_allocated(),
        }

    if control:
        seconds = blocks(r, 0, end, 0, lambda j: a.baseline(r, j))["seconds"]
        need(
            [x["step"] for x in r.strategy_state["growth_history"]]
            == list(range(600, 20001, 100)),
            "baseline growth",
        )
        if not curve:
            save(end, "live", r.splats.state_dict(), 0.01, seconds)
        detail["policy"] = None
    else:
        import quality_4m_triton as triton_adam

        original = o.prefix_update

        def prefix_update(r, j):
            return sample_opt(r, j, lambda: original(r, j), events)

        # The inherited call has already incremented the moment clock. Fused Adam
        # increments it itself. Avoid any changes to LR, pairing or other groups.
        def fused(param, g, state, step, lr, eps):
            opt = next(
                op
                for op in r.optimizers.values()
                if op.param_groups[0]["params"][0] is param
            )
            state["step"].sub_(1)
            opt.step()

        triton = triton_adam.update
        with patch.object(triton_adam, "update", fused if m == "fused" else triton):
            if start == 0:
                with (
                    patch.object(t.n, "run_blocks", blocks),
                    patch.object(o, "prefix_update", prefix_update),
                ):
                    tick = sync()
                    o.prefix(
                        r,
                        p,
                        ident,
                        key(job),
                        ident["fit_s"],
                        cache,
                        detail["transfer_s"],
                    )
                rec = o.m.receipt(p / "shared")
                detail["checkpoint_write_s"] += max(
                    0.0,
                    sync()
                    - tick
                    - (rec["seconds"] - rec["setup"])
                    - detail["checkpoint_write_s"],
                )
                need(
                    rec["resets"] == [3000, 6000]
                    and set(rec["clocks"].values()) == {12000}
                    and len(rec["checks"]) == len(o.CHECKS),
                    "prefix invariants",
                )
                need(
                    [row["step"] for row in rec["growth"]]
                    == list(range(600, 12000, 100)),
                    "growth history",
                )
                folder = p / "shared"
                start = 12000
            else:
                if source:
                    folder = Path(source["path"])
                    rec = source["record"]
                else:
                    ref = directory(task("dev", s, i, "DRGS")) / "fit"
                    folder = ref / ("shared" if start == 12000 else str(start))
                    rec = (
                        o.m.receipt(folder)
                        if start == 12000
                        else load(folder / "fork.json")
                    )
                load_pair(r, rec, ident)
                detail["prefix_s"] = rec["seconds"]
            need(
                rec["updates"] == start
                and sha(folder / "fork.pt") == rec["checkpoint"]
                and sha(folder / "ema.pt") == rec["ema"],
                "fork integrity",
            )
            detail["fork_hash"] = rec["checkpoint"]
            if start == 15000:
                detail["fork15"] = rec["checkpoint"]
            o.e.restore(r, folder / "fork.pt", start)
            r.cfg.near_plane = ident["band"]
            r.cfg.strategy.absgrad = False
            ema = torch.load(
                folder / "ema.pt", map_location=r.device, weights_only=True
            )
            steps = t.n.clocks(r)
            need(
                steps == rec["clocks"] and len(r.splats["means"]) == rec["gaussians"],
                "fork clocks",
            )
            common = PIN["common"].copy()
            tail = PIN["short"].copy()
            if m == "standard":
                tail["domain"] = "standard"
            if m == "no_rms":
                tail["rms"] = 0.0
            if m == "single_sh":
                common["period"] = tail["period"] = 1
            detail.update(common=common, tail=tail)
            tick = sync()
            weights = None if m == "no_feature" else t.feature_weights(r.device)
            if start == 12000 and m != "no_swap":
                detail["allocation"] = t.redistribute(r, ema, common["swap_bp"])
                need(
                    detail["allocation"]["moved"] > 0 and t.n.clocks(r) == steps,
                    "redistribution",
                )
            need(len(r.splats["means"]) == rec["gaussians"], "population")
            prior = rec["seconds"] + sync() - tick
            stats = []
            original_direction = t.q.local_direction

            def direction(g, d, guard):
                return original_direction(g, d, guard and m != "no_projection")

            def step(j):
                data = cache[r.order[j]]
                r.check_camera(j, data["image_id"])
                rgb = o.render(r, data)
                target = data["image"][None].float().div_(255)
                cfg = common if j < 15000 else tail
                if m == "no_feature":
                    from gsplat.losses import l1_loss, ssim_loss

                    loss = torch.lerp(
                        l1_loss(rgb, target).mean(),
                        ssim_loss(rgb.movedim(3, 1), target.movedim(3, 1)),
                        cfg["ssim"],
                    )
                    mse = torch.nn.functional.mse_loss(rgb, target)
                    loss = loss + cfg["mse"] * mse
                    if cfg.get("rms"):
                        loss = loss + cfg["rms"] * torch.sqrt(mse + (4 / 255) ** 2)
                    loss.backward()
                    loss = loss.detach()
                else:
                    loss = (t.backward if j < 15000 else aa.backward)(
                        rgb, target, cfg, j, weights, stats
                    )
                sample_opt(r, j, lambda: t.optimize(r, cfg, j, steps), events)
                if (j + 1 - 12000) % o.l.INTERVAL == 0:
                    with torch.no_grad():
                        for k, w in r.splats.items():
                            ema[k].lerp_(w, 1 - 2 ** (-o.l.INTERVAL / cfg["half_life"]))
                return loss

            with patch.object(t.q, "local_direction", direction):
                seconds = blocks(r, start, end, prior, step)["seconds"]
            need(t.n.clocks(r) == steps == t.q.p.expected(tail), "final clocks")
            need(
                len(stats)
                == (0 if m == "no_feature" else (end - max(start, 14000)) // 2),
                "feature clock",
            )
            need(all(w.grad is None for w in r.splats.values()), "pending gradient")
            detail.update(
                clocks=steps,
                feature_calls=len(stats),
                conflict=torch.stack(stats).mean().item() if stats else None,
            )
            save(end, "ema", ema, ident["band"], seconds)
        del cache
    detail.update(
        training_s=seconds,
        peak_bytes=torch.cuda.max_memory_allocated(),
        reserved_bytes=torch.cuda.max_memory_reserved(),
        history=False,
    )
    detail["optimizer_samples"] = [
        {"index": j, "ms": l.elapsed_time(h)} for j, l, h in events
    ]
    detail["optimizer_ms"] = (
        mean(e["ms"] for e in detail["optimizer_samples"]) if events else None
    )
    write(p / "growth.json", r.strategy_state["growth_history"])
    if not control:
        apply_model(r, p / states[-1]["file"], end)
        tick = sync()
        detail["policy"] = calibration.calibration(r, ident["band"])
        detail["policy_wall_s"] = sync() - tick
    return detail
