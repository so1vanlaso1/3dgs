"""Conservative paired comparisons and evidence exports. No parameter selection."""

from collections import Counter, defaultdict
from statistics import mean, median, stdev

import inventory
from core import (
    EXT,
    MESH,
    METRICS,
    OUT,
    PIN,
    VAR,
    directory,
    key,
    load,
    need,
    table,
    write,
)
from run import completed

RES = (
    "seconds",
    "peak_bytes",
    "reserved_bytes",
    "gaussians",
    "model_bytes",
    "fps",
    "optimizer_ms",
    "conflict",
)


def groups(data, fields):
    r = defaultdict(list)
    for x in data:
        r[tuple(x[f] for f in fields)].append(x)
    return r


def avg(items, k):
    vals = [r.get(k) for r in items]
    return mean(vals) if vals and None not in vals else None


def collect(reg, failures):
    results, views, meshes, status = [], [], [], []
    for t, j in reg["jobs"].items():
        base = {
            k: j[k]
            for k in (
                "benchmark",
                "task",
                "protocol",
                "method",
                "scene",
                "seed",
                "device",
                "new_updates",
            )
        }
        base.update(
            revision=reg["revision"],
            dataset=PIN["jobs"][j["scene"]]["manifest"],
            configuration=key(j),
        )
        root = directory(t)
        for mode in ("fit", "score", "mesh"):
            stage = root / mode
            if (stage / "complete.json").exists():
                meta = stage / "execution.json"
                base[mode + "_revision"] = (
                    load(meta)["revision"] if meta.exists() else reg["revision"]
                )
        if t in failures:
            status.append(dict(base, status="failed", reason=failures[t][-1000:]))
            continue
        if j["protocol"] == "mesh":
            ok = completed(j, "mesh", False)
            if ok:
                for m in load(root / "mesh/mesh.json"):
                    meshes.append(dict(base, **m))
            status.append(dict(base, status="complete" if ok else "missing"))
            continue
        if not (completed(j, "fit", False) and completed(j, "score", False)):
            status.append(dict(base, status="missing"))
            continue
        f = load(root / "fit/fit.json")
        ident = f["identity"]
        samples = load(root / "fit/monitor.json")["telemetry"]
        isolated = bool(samples) and all(
            x.get("compute_processes") == 1 and x.get("worker_pid_visible")
            for x in samples
        )
        historical = f["history"]
        policy = (f.get("policy") or {}).get("seconds", 0.0)
        wall = sum(load(root / m / "wall.json")["seconds"] for m in ("fit", "score"))
        base.update(
            peak_compute_processes=max(
                (
                    x["compute_processes"]
                    for x in samples
                    if x.get("compute_processes") is not None
                ),
                default=None,
            ),
            source_revision=f.get(
                "revision",
                base.get("fit_revision", reg["revision"])
                if not historical
                else "pinned historical receipt",
            ),
            history=historical,
            isolated=isolated and not historical,
            initial=ident.get("initial"),
            order=ident.get("order", f.get("camera_order")),
            training_s=f["training_s"],
            deployment_s=policy,
            wall_s=wall,
            initialization_s=ident.get("initialization_s"),
            **{
                k: f.get(k)
                for k in (
                    "peak_bytes",
                    "reserved_bytes",
                    "optimizer_ms",
                    "conflict",
                    "checkpoint_write_s",
                    "preparation_s",
                    "transfer_s",
                    "decode_s",
                    "decode_transfer_s",
                    "warmup_s",
                    "policy_wall_s",
                    "prefix_s",
                    "fork_hash",
                    "fork15",
                )
            },
        )
        for v in load(root / "score/scores.json"):
            values = v.pop("views")
            primary = v["condition"] == (
                "native" if j["method"] in ("control", *EXT) else "deployment"
            )
            row = dict(
                base,
                **v,
                primary=primary,
                views=len(values),
                gaussians=v["count"],
                model_bytes=(root / "fit" / v["file"]).stat().st_size,
                targets=key(
                    [(x["view"], x["width"], x["height"], x["target"]) for x in values]
                ),
            )
            row["seconds"] += policy if v["condition"] == "deployment" else 0
            row["ms_per_iteration"] = 1000 * v["seconds"] / v["updates"]
            for k in (*METRICS, *["trainer_" + k for k in METRICS]):
                row[k] = avg(values, k)
            results.append(row)
            if primary:
                status.append(dict(row, status="complete"))
            for item in values:
                views.append(
                    dict(
                        task=t,
                        scene=j["scene"],
                        seed=j["seed"],
                        protocol=j["protocol"],
                        method=j["method"],
                        updates=v["updates"],
                        condition=v["condition"],
                        primary=primary,
                        **item,
                    )
                )
    return results, views, meshes, status


def paired(ref, other, contrast):
    need(
        all(
            ref[k] == other[k]
            for k in ("targets", "device", "scene", "seed", "protocol", "dataset")
        ),
        "nonpaired " + contrast,
    )
    external = other["method"] in EXT
    if not external:
        need(
            ref["initial"] == other["initial"] and ref["order"] == other["order"],
            "initialization or camera order",
        )
    if contrast in ("standard", "no_rms"):
        need(
            ref.get("fork15") and ref["fork15"] == other.get("fork15"),
            "different 15K parent",
        )
    timing = (
        ref["isolated"]
        and other["isolated"]
        and not (ref.get("prefix_s") and ref.get("seed") != 42)
    )
    if contrast == "near":
        timing = False
    d = {
        "contrast": contrast,
        "scene": ref["scene"],
        "seed": ref["seed"],
        "protocol": ref["protocol"],
        "ref": ref["task"],
        "other": other["task"],
        "ref_updates": ref["updates"],
        "other_updates": other["updates"],
        "ref_seconds": ref["seconds"],
        "other_seconds": other["seconds"],
        "timing_eligible": timing,
        "speedup": other["seconds"] / ref["seconds"] if timing else None,
    }
    for k in (*METRICS, *RES, *["trainer_" + k for k in METRICS]):
        a, b = ref.get(k), other.get(k)
        if None not in (a, b):
            d["full_" + k] = a
            d["other_" + k] = b
            d[k] = a - b
    return d


def joint(full, native, clip):
    d = paired(full, clip, "robustness")
    other = paired(full, native, "native")
    misses = []
    for label, v, prefix in (
        ("native trainer", other, "trainer_"),
        ("clip trainer", d, "trainer_"),
        ("clip PNG", d, ""),
    ):
        for k in METRICS[:3]:
            delta = v[prefix + k]
            d[label + " " + k] = delta
            if not (delta < 0 if k.startswith("lpips") else delta > 0):
                misses.append(label + " " + k)
    d.update(
        quality_pass=not misses,
        misses=", ".join(misses),
        speed_target=d["speedup"] >= 2 if d["speedup"] else None,
    )
    return d


def contrasts(results):
    pairs = []
    for (proto, s, i), group in groups(results, ("protocol", "scene", "seed")).items():
        main = {x["method"]: x for x in group if x["primary"]}
        if "DRGS" not in main:
            continue
        ref = main["DRGS"]
        for k, v in main.items():
            if k == "DRGS":
                continue
            pairs.append(paired(ref, v, k))
        for r in group:
            if r["condition"] == "nominal":
                pairs.append(paired(ref, r, "near"))
        if proto != "dev" or "control" not in main:
            continue
        clip = next(x for x in group if x["condition"] == "clip")
        pairs.append(joint(ref, main["control"], clip))
        if i != 42:
            continue
        curves = {
            m: {
                v["updates"]: v
                for v in group
                if v["method"] == m and v["condition"] in ("live", "native")
            }
            for m in ("DRGS", "control")
        }
        a, b = curves.values()
        need(
            sorted(a) == list(range(3000, 21001, 3000))
            and sorted(b) == list(range(3000, 30001, 3000)),
            "incomplete milestones",
        )
        pairs.append(paired(a[21000], b[21000], "equal_live"))
        pairs.append(paired(ref, b[21000], "equal_deployed"))
        budget = min(a[21000]["seconds"], b[30000]["seconds"])
        take = lambda c, budget=budget: max(
            (v for v in c.values() if v["seconds"] <= budget),
            key=lambda v: v["updates"],
            default=None,
        )
        if take(a) and take(b):
            matched = paired(take(a), take(b), "common_time")
            if matched["timing_eligible"]:
                pairs.append(dict(matched, budget=budget))
    return pairs


def distribution(pairs):
    stats = []
    for (proto, c), g in groups(pairs, ("protocol", "contrast")).items():
        for scope, v in [
            ("all", g),
            *((s, part) for (s,), part in groups(g, ("scene",)).items()),
        ]:
            for k in (*METRICS, *RES, "speedup"):
                xs = [
                    x[k]
                    for x in v
                    if x.get(k) != None
                    and (
                        k not in ("seconds", "speedup", "fps", "optimizer_ms")
                        or x["timing_eligible"]
                    )
                ]
                if not xs:
                    continue
                lower = k.startswith("lpips") or k in (
                    "seconds",
                    "model_bytes",
                    "gaussians",
                    "peak_bytes",
                    "reserved_bytes",
                    "optimizer_ms",
                    "conflict",
                )
                pivot = int(k == "speedup")
                wins = sum(x < pivot if lower else x > pivot for x in xs)
                stats.append(
                    {
                        "protocol": proto,
                        "contrast": c,
                        "scope": scope,
                        "metric": k,
                        "n": len(xs),
                        "mean": mean(xs),
                        "sd": stdev(xs) if len(xs) > 1 else None,
                        "median": median(xs),
                        "worst": max(xs) if lower else min(xs),
                        "favorable": wins,
                        "unfavorable": len(xs) - wins - xs.count(pivot),
                    }
                )
    return stats


def generate(reg, failures):
    result, views, meshes, runs = collect(reg, failures)
    main = [x for x in result if x["primary"]]
    pairs = contrasts(result)
    stats = distribution(pairs)
    aggregate = []
    # Equal-scene summaries over repeated seeds are separate from per-case effects.
    repeated = []
    for (scene,), part in groups(
        [r for r in pairs if r["contrast"] == "robustness" and r["seed"] != 42],
        ("scene",),
    ).items():
        for k in (*METRICS, "speedup"):
            values = [r[k] for r in part if r.get(k) is not None]
            if values:
                repeated.append(
                    {
                        "scene": scene,
                        "metric": k,
                        "seeds": len(values),
                        "mean": mean(values),
                        "sd": stdev(values) if len(values) > 1 else None,
                        "median": median(values),
                        "minimum": min(values),
                        "maximum": max(values),
                        "quality_passes": sum(r["quality_pass"] for r in part),
                    }
                )
    table(OUT / "benchmark_seed_summary.csv", repeated)
    for (proto, m, i), part in groups(main, ("protocol", "method", "seed")).items():
        aggregate.append(
            dict(
                protocol=proto,
                method=m,
                seed=i,
                scenes=len(part),
                views=sum(x["views"] for x in part),
                complete_nine=len(part) == 9,
                **{k: avg(part, k) for k in (*METRICS, *RES)},
            )
        )
    ablation = [x for x in pairs if x["contrast"] in (*VAR, "near")]
    robustness = [x for x in pairs if x["contrast"] == "robustness"]
    for n, items in {
        "runs": runs,
        "per_view": views,
        "per_scene": result,
        "aggregate": aggregate,
        "timing": main,
        "resources": main,
        "ablation": ablation,
        "robustness": robustness,
        "mesh": meshes,
        "paired": pairs,
        "statistics": stats,
    }.items():
        table(OUT / f"benchmark_{n}.csv", items)
    comparisons = []
    for (proto, s, i, v), part in groups(
        [r for r in views if r["primary"]], ("protocol", "scene", "seed", "view")
    ).items():
        full = next((r for r in part if r["method"] == "DRGS"), None)
        if full:
            for r in part:
                if r is full:
                    continue
                need(full["target"] == r["target"], "paired target")
                comparisons.append(
                    dict(
                        protocol=proto,
                        scene=s,
                        seed=i,
                        view=v,
                        other=r["method"],
                        path=full["path"],
                        other_path=r["path"],
                        **{k: full[k] - r[k] for k in METRICS},
                    )
                )
    table(OUT / "benchmark_view_differences.csv", comparisons)
    for k, g in groups(meshes, ("scene", "condition")).items():
        need(len({v["cameras"] for v in g}) == 1, "mesh camera mismatch")
    history = inventory.history()
    summary = {
        "history": history,
        "counts": dict(Counter(x["status"] for x in runs)),
        "failures": list(failures),
        "aggregate": aggregate,
        "work": reg["workload"],
        "reused": [x["task"] for x in main if x["history"]],
        "robustness": {
            "passed": sum(x["quality_pass"] for x in robustness),
            "total": len(robustness),
        },
        "edits": {
            "verified": sum(x["edit_passed"] for x in meshes),
            "conditions": len(meshes),
        },
        "complete": all(x["status"] == "complete" for x in runs) and not failures,
    }
    write(OUT / "benchmark_summary.json", summary)
    narrative(summary, pairs, meshes, stats, main)
    import export

    export.tables(main, result, aggregate, pairs, meshes, robustness, reg)
    export.figures(main, result, pairs, views, meshes, comparisons)
    print("Report status", summary["counts"], flush=True)


def narrative(summary, pairs, meshes, stats, main):
    h = summary["history"]
    lines = [
        "# DualRangeGS | final scientific verification",
        "",
        f"Completion counts by task are {summary['counts']}. See benchmark_runs.csv for missing and failed tasks. Reused endpoints are listed in benchmark_summary.json. A missing contrast is unverified.",
        "",
        "## Existing evidence",
        f"The nine original development scenes passed the strict quality comparisons, with {h['speed']:.4f}× aggregate acceleration against the modified 30K project control. Five of six additional pairs passed. Bicycle 44 failed. The archived official means were {h['official']}. Earlier reports exposed these scenes. These runs verify one retained method without reopening selection.",
        "",
        "## Measured contrasts",
        "Positive PSNR and SSIM differences and negative LPIPS differences favor DRGS. Each comparison below uses benchmark_paired.csv, with configuration hashes, absolute metrics and checkpoint paths in benchmark_per_scene.csv. The common-time comparison uses the last live state before a shared measured budget. It does not estimate continuous time to quality.",
        "",
    ]
    for c in (
        *EXT,
        "control",
        "equal_live",
        "equal_deployed",
        "common_time",
        *VAR,
        "near",
    ):
        g = [
            x
            for x in pairs
            if x["contrast"] == c
            and (
                x["protocol"] == "official"
                if c in EXT or c == "control"
                else x["protocol"] not in ("official", "closeout")
            )
        ]
        if not g:
            lines.append(f"- {c} — unverified.")
            continue
        delta = [avg(g, k) for k in METRICS]
        ok = [delta[0] > 0, delta[1] > 0, delta[2] < 0, delta[3] < 0]
        supported = (
            "supported for these pairs"
            if all(ok)
            else "partially supported or mixed"
            if any(ok)
            else "unsupported"
        )
        if (
            c in (*EXT, "control", "equal_live", "equal_deployed", "common_time")
            and len(g) != 9
        ):
            supported = "incomplete, benchmark-wide conclusion unverified"
        valid = [x for x in g if x["timing_eligible"]]
        time_text = "Matched timing unverified."
        if valid:
            ratio = sum(x["other_seconds"] for x in valid) / sum(
                x["ref_seconds"] for x in valid
            )
            time_text = (
                f"Comparator/DRGS time {ratio:.3f}× across {len(valid)} eligible pairs."
            )
        lines.append(
            f"- {c} — joint mean quality advantage {supported}. Across {len(g)} pairs the differences in PSNR, SSIM, VGG and Alex are "
            + ", ".join(f"{v:+.6f}" for v in delta)
            + f". {time_text}"
        )
    lines += ["", "## Efficiency and cross-backbone evidence"]
    for c in (*EXT, "control", "single_sh", "fused", "standard"):
        subset = [
            x
            for x in pairs
            if x["contrast"] == c
            and (x["protocol"] == "official" if c in (*EXT, "control") else True)
        ]
        if not subset:
            continue
        both = sum(r["lpips_vgg"] < 0 and r["lpips_alex"] < 0 for r in subset)
        lines.append(
            f"- {c} — both LPIPS scores decreased on {both}/{len(subset)} pairs. Mean Alex change {avg(subset, 'lpips_alex'):+.6f}."
        )
        timed = [x for x in subset if x["timing_eligible"]]
        if timed:
            diff = avg(timed, "seconds")
            opt = avg(timed, "optimizer_ms")
            lines.append(
                f"  Mean charged-time change {diff:+.3f} s across {len(timed)} pairs. "
                + (
                    f"Sampled optimizer change {opt:+.4f} ms per call."
                    if opt is not None
                    else "No paired optimizer sample."
                )
                + " See benchmark_timing.csv."
            )
    lines += [
        "",
        "## Replication and editing",
        f"Strict quality passes {summary['robustness']['passed']}/{summary['robustness']['total']} in the returned pairs. The original Bicycle 44 result remains a failure regardless of replay. See benchmark_robustness.csv for all nine checks and benchmark_statistics.csv for signed changes, dispersion, medians and worst effects. Three seeds per additional scene do not support confident population inference.",
        "",
    ]
    for c in ("matched", "deployed"):
        for s in MESH:
            arms = {
                r["method"]: r
                for r in meshes
                if r["condition"] == c and r["scene"] == s
            }
            if not {"DRGS", "control"} <= arms.keys():
                lines.append(f"- {s} {c} — comparison unverified.")
                continue
            a, b = arms["DRGS"], arms["control"]
            dif = [
                a[k] - b[k]
                for k in ("clean_components", "clean_boundary", "clean_nonmanifold")
            ]
            label = (
                "mixed"
                if min(dif) < 0 < max(dif)
                else "no increase"
                if max(dif) <= 0
                else "higher defect counts"
            )
            lines.append(
                f"- {s} {c} — DRGS edit persisted {a['edit_passed']}, control {b['edit_passed']}. Clean components, boundary and nonmanifold edge count changes {dif} ({label}). See benchmark_mesh.csv and reopen.json."
            )
    lines += [
        "",
        "## Interpretation limits",
        "The full framework combines inherited Gaussian rasterization, adaptive density control, fused optimization, perceptual features and TSDF. The isolated standard-range contrast tests alternating feature inputs only. Mixed components do not establish novelty. The no-feature fork starts before the first feature call. The paired SH contrast also changes its optimizer clock and rate multiplier. Fused Adam timing includes measured implementation overhead. Earlier opacity-reset and growth data in history/stage2_comparisons.csv are supporting history only. No late-density causal claim for final DRGS follows.",
        "",
        "Trainers retain their own normalization, renderers, image processing, iteration semantics and sampling policies. Compare method time with end-to-end worker time. Combined external decode and transfer are nested in initialization. Missing component clocks are unknown. Shared GPU use is allowed. Sampled concurrent processes or unavailable telemetry exclude training speedups. Raw durations and FPS can reflect contention. A single execution cannot establish a timing distribution. LPIPS is a learned proxy. Expected-depth and ray comparisons measure internal consistency. Inspect the fixed rays and failed edits manually for semantic correspondence. No independent physical geometry reference is available.",
        "",
        "## Manuscript insertion",
        "Use ch3 tables for design, ch4 for protocol and hardware, ch5 for reconstruction and timing, ch6 for controlled changes and seed outcomes and ch7 for extraction and edits. Include unsuccessful examples and separate named controls from the sole proposed method. Figures use fixed first and middle cameras or explicitly labelled extrema. All underlying images are included.",
    ]
    write(OUT / "FINAL_BENCHMARK_REPORT.md", "\n".join(lines) + "\n")
