"""Render once, then score the same stored bytes with both independent backbones."""

import math
from time import perf_counter

import numpy as np
import torch
from core import (
    DATA,
    METRICS,
    OUT,
    cameras,
    digest,
    inputs,
    load,
    manifest,
    need,
    rows,
    sha,
    write,
)
from PIL import Image


def now():
    torch.cuda.synchronize()
    return perf_counter()


def rgb8(t):
    return t.detach().clamp(0, 1).mul(255).round().byte().cpu().numpy()


def fps(render, count):
    with torch.no_grad():
        for i in [0, count // 2, count - 1]:
            render(i)
        start = now()
        for _ in range(3):
            for i in range(count):
                render(i)
        return 3 * count / (now() - start)


def scorers():
    from run_quality_4j import scorer

    base = scorer()
    from lpipsPyTorch.modules.lpips import LPIPS

    return (*base, LPIPS("alex", "0.1").cuda().eval())


def tensors(pair, device="cuda"):
    need(
        pair.dtype == np.uint8
        and pair.ndim == 3
        and pair.shape[1] % 2 == 0
        and pair.shape[2] == 3,
        "RGB8 pair",
    )
    return [
        torch.from_numpy(x.copy())
        .to(device)
        .permute(2, 0, 1)
        .contiguous()[None]
        .float()
        / 255
        for x in np.split(pair, 2, axis=1)
    ]


def score_folder(folder, job, metrics, views):
    scene = job["scene"]
    expected = cameras(
        scene, "official" if job["protocol"] in ("official", "closeout") else "dev"
    )
    names = expected.get("development", expected["test"])
    need(names == [x["name"] for x in views], "view sequence")
    official = {
        x["view"]: x["target"]
        for x in rows(DATA / "official_pairs.csv")
        if x["scene"] == scene
    }
    meta = {v["name"]: v for v in load(manifest(scene))["views"]}
    result = []
    elapsed = 0.0
    for i, v in enumerate(views):
        path = folder / f"{i:04}.png"
        pair = np.asarray(Image.open(path).convert("RGB"))
        h, w = pair.shape[0], pair.shape[1] // 2
        ref = meta[v["name"]]
        with Image.open(inputs(scene) / scene / "images" / ref["name"]) as im:
            need((w, h) == im.size, f"resolution {ref}")
        target = digest(pair[:, :w].tobytes())
        need(target == v["decoded_rgb_sha256"], "target changed")
        if job["protocol"] in ("official", "closeout"):
            need(target == official[v["name"]], f"official target {v['name']}")
        tick = now()
        gt, pred = tensors(pair)
        values = {
            k: fn(pred, gt).item() for k, fn in zip(METRICS, metrics, strict=True)
        }
        need(all(map(math.isfinite, values.values())), "nonfinite score")
        elapsed += now() - tick
        result.append(
            dict(
                view=v["name"],
                width=w,
                height=h,
                target=target,
                pair_sha256=sha(path),
                path=path.relative_to(OUT).as_posix(),
                **values,
                **{"trainer_" + k: v[k] for k in METRICS if k in v},
            )
        )
    return result, elapsed


@torch.no_grad()
def render_project(r, folder, n, near):
    folder.mkdir(parents=True, exist_ok=True)
    r.cfg.near_plane = near
    degree = min((n - 1) // r.cfg.sh_degree_interval, r.cfg.sh_degree)
    samples = [r.valset[i] for i in range(len(r.valset))]
    prepared = [
        (x["camtoworld"][None].cuda(), x["K"][None].cuda(), *x["image"].shape[:2])
        for x in samples
    ]

    def render(i):
        c, k, h, w = prepared[i]
        return r.stage.render(
            r.scene.id,
            camtoworlds=c,
            Ks=k,
            width=w,
            height=h,
            sh_degree=degree,
            near_plane=near,
            far_plane=r.cfg.far_plane,
            masks=None,
        )[0].clamp(0, 1)

    views = []
    r.vgg.cuda()
    speed = fps(render, len(samples))
    seconds = metric_s = 0
    for i, x in enumerate(samples):
        need("mask" not in x, "unexpected mask")
        pixels = x["image"].byte().numpy()
        gt = x["image"].cuda().float().permute(2, 0, 1)[None] / 255
        tick = now()
        image = render(i)
        seconds += now() - tick
        tick = now()
        rgb = image.permute(0, 3, 1, 2)
        vals = {
            k: fn(rgb, gt).item()
            for k, fn in zip(METRICS, (r.psnr, r.ssim, r.vgg, r.lpips), strict=True)
        }
        metric_s += now() - tick
        need(all(map(math.isfinite, vals.values())), "nonfinite trainer score")
        views.append(
            dict(
                name=r.parser.image_names[r.valset.indices[i]],
                decoded_rgb_sha256=digest(pixels.tobytes()),
                **vals,
            )
        )
        Image.fromarray(np.concatenate((pixels, rgb8(image[0])), axis=1)).save(
            folder / f"{i:04}.png", compress_level=2
        )
    r.vgg.cpu()
    return views, seconds, speed, metric_s


def conditions(job, detail):
    m = job["method"]
    states = detail["states"]
    band = detail["identity"]["band"]
    if m == "control":
        for state in states[:-1]:
            yield state, "live", 0.01
        yield states[-1], "native", 0.01
        if job["protocol"] != "official":
            yield states[-1], "clip", band
    else:
        for state in states[:-1]:
            yield state, "live", state["near"]
        policy = detail["policy"]
        from quality_4v_engine import planes
        from run_quality_4x import decide

        need(policy["decision"] == decide(policy["scores"]), "calibration decision")
        near = planes(band)[policy["decision"]["source"]]
        if m == "DRGS" and job.get("protocol") != "official":
            yield states[-1], "nominal", band
        yield states[-1], "deployment", near


@torch.no_grad()
def evaluate(job, root, fit, detail, r):
    metrics = scorers()
    scored = []
    if r is None:
        state = detail["states"][0]
        predictions = fit / "renders"
        views, seconds = score_folder(predictions, job, metrics, detail["views"])
        scored.append(
            dict(
                **state,
                condition="native",
                render_s=detail["render_s"],
                fps=detail["fps"],
                metrics_s=seconds,
                views=views,
            )
        )
    else:
        from internal import apply_model

        cache = {}
        for state, condition, near in conditions(job, detail):
            k = (state["file"], near)
            if k not in cache:
                need(sha(fit / state["file"]) == state["checkpoint"], "model digest")
                need(
                    apply_model(r, fit / state["file"], state["updates"])
                    == state["near"],
                    "stored plane",
                )
                folder = root / (condition + str(state["updates"]))
                raw, render_s, speed, trainer_s = render_project(
                    r, folder, state["updates"], near
                )
                views, metric_s = score_folder(folder, job, metrics, raw)
                cache[k] = dict(
                    state,
                    near=near,
                    render_s=render_s,
                    trainer_metrics_s=trainer_s,
                    fps=speed,
                    metrics_s=metric_s,
                    views=views,
                )
            scored.append(dict(cache[k], condition=condition))
    write(root / "scores.json", scored)
