"""Use upstream training code in isolated interpreters. Observe loop boundaries only."""

import argparse
import inspect
import random
import shlex
import shutil
import sys
from pathlib import Path

from core import (
    CACHE,
    FAST,
    GRAPH,
    ROOT,
    cameras,
    digest,
    inputs,
    key,
    load,
    manifest,
    need,
    read,
    sha,
    write,
)


def upstream(name):
    # Project examples/utils.py shadows both upstream namespace packages.
    repo = CACHE / name
    sys.path[:] = [str(repo), str(CACHE / (name + "-libs"))] + [
        x for x in sys.path if x not in (str(ROOT / "examples"), str(ROOT / "scripts"))
    ]
    import train

    need(
        Path(train.__file__).resolve() == repo / "train.py", "upstream module collision"
    )
    return repo, train


def arguments(repo, train, name, s, source, out, data_device="cuda"):
    parser = argparse.ArgumentParser()
    model, opt, pipe = (
        train.ModelParams(parser),
        train.OptimizationParams(parser),
        train.PipelineParams(parser),
    )
    stock = ["-i", "images", "--eval"]
    if name == "FastGS":
        (cmd,) = [
            shlex.split(line)
            for line in read(repo / "train_base.sh").splitlines()
            if line.startswith("CUDA_VISIBLE_DEVICES=")
            and f" -s ./datasets/mipnerf360/{s} " in line
        ]
        k = cmd.index("--test_iterations")
        stock = cmd[cmd.index("-i") : k] + cmd[k + 2 :]
    opts = parser.parse_args(
        [*stock, "-s", str(source), "-m", str(out), "-r", "1", "--data_device", data_device]
    )
    need(
        opts.iterations == 30000
        and opts.eval
        and opts.sh_degree == 3
        and opts.optimizer_type == "default",
        "changed upstream recipe",
    )
    return opts, [obj.extract(opts) for obj in (model, opt, pipe)]


def instrument(fn, begin, end, visit):
    src = inspect.getsource(fn)
    header = "    for iteration in range(first_iter, opt.iterations + 1):"
    selected = "        viewpoint_cam = viewpoint_stack.pop(rand_idx)"
    need(src.count(header) == src.count(selected) == 1, "upstream changed")
    src = src.replace(header, "    start_measurement(scene)\n" + header).replace(
        selected, selected + "\n        record_camera(viewpoint_cam.image_name)"
    )
    src += "\n    finish_measurement(scene,gaussians,pipe,background)\n"
    env = dict(
        fn.__globals__,
        start_measurement=begin,
        finish_measurement=end,
        record_camera=visit,
    )
    exec(compile(src, inspect.getfile(fn), "exec"), env)  # noqa: S102 - pinned trainer source
    return env["training"]


def run(job, p, dataset=None):
    import numpy as np
    import torch
    from PIL import Image
    from scoring import fps, now, rgb8

    name, s = job["method"], job["scene"]
    repo, train = upstream(name)
    tick = now()
    source = p / "input360"
    if dataset is None:
        sparse = source / "sparse/0"
        sparse.mkdir(parents=True)
        for f in (inputs(s) / s / "sparse/0").glob("*.bin"):
            shutil.copyfile(f, sparse / f.name)
            need(
                sha(sparse / f.name) == load(manifest(s))["prepared"][f.name], "sparse copy"
            )
        (source / "images").symlink_to(inputs(s) / s / "images", target_is_directory=True)
        split_ = cameras(s, "official")
    else:
        source = dataset["path"]
        sparse = source / "sparse/0"
        split_ = dataset["split"]
    model = p / "model"
    opts, args = arguments(repo, train, name, s if dataset is None else dataset["preset"],
                           source, model, "cuda" if dataset is None else "cpu")
    revision = FAST if name == "FastGS" else GRAPH
    detail = {
        "method": name,
        "updates": 30000,
        "revision": revision,
        "arguments": vars(opts),
        "policy": None,
        "history": False,
        "transfer_s": None,
        "decode_s": None,
        "preparation_s": now() - tick,
    }
    write(p / "preset.json", detail)
    order = []
    times = {}

    def short(x):
        return Path(x).stem

    def begin(scene):
        nonlocal tick
        from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary

        if dataset is not None:
            initial = scene.gaussians._xyz.detach().cpu().numpy()
            need(digest(initial.tobytes()) == dataset["initial_xyz_sha256"], "external initialization changed")
        cams = {
            c.name: c
            for c in read_extrinsics_binary(str(sparse / "images.bin")).values()
        }
        calibration = read_intrinsics_binary(str(sparse / "cameras.bin"))
        active = {}
        for label, group in [
            ("train", scene.getTrainCameras()),
            ("test", scene.getTestCameras()),
        ]:
            expected = {short(x): x for x in split_[label]}
            need(
                len(group) == len(expected) == len(split_[label])
                and {short(c.image_name) for c in group} == set(expected),
                "external split",
            )
            for c in group:
                n = expected[short(c.image_name)]
                with Image.open(source / "images" / n) as im:
                    need(im.size == (c.image_width, c.image_height), n)
                ref = cams[n]
                intr = calibration[ref.camera_id]
                fx = intr.params[0]
                fy = fx if intr.model == "SIMPLE_PINHOLE" else intr.params[1]
                need(
                    np.allclose(c.R, ref.qvec2rotmat().T)
                    and np.allclose(c.T, ref.tvec),
                    f"pose mismatch {n}",
                )
                need(
                    np.allclose(
                        [c.FoVx, c.FoVy],
                        2
                        * np.arctan(
                            [c.image_width / (2 * fx), c.image_height / (2 * fy)]
                        ),
                    ),
                    f"focal mismatch {n}",
                )
                if dataset is not None:
                    projection = c.projection_matrix
                    need(np.allclose(projection[2, :2].cpu().numpy(),
                                     [2 * intr.params[2] / c.image_width - 1,
                                      2 * intr.params[3] / c.image_height - 1]),
                         f"principal point mismatch {n}")
                active[n] = {
                    "K_parameters": intr.params.tolist(),
                    "R": c.R.tolist(),
                    "T": c.T.tolist(),
                    "fov": [float(c.FoVx), float(c.FoVy)],
                    "size": [c.image_width, c.image_height],
                    "split": label,
                }
        need(len(scene.getTrainCameras()) == len(split_["train"]), "training split")
        write(p / "cameras.json", active)
        detail["identity"] = {
            "initialization_s": now() - tick,
            "scene_scale": float(scene.cameras_extent),
            "device": job["device"],
            "seed": 42,
        }
        torch.cuda.reset_peak_memory_stats()
        tick = now()

    @torch.no_grad()
    def finish(scene, g, pipe, bg):
        elapsed = now() - tick
        need(len(order) == 30000, "upstream update count")
        write(p / "camera_order.json", order)
        detail.update(
            training_s=elapsed,
            peak_bytes=torch.cuda.max_memory_allocated(),
            reserved_bytes=torch.cuda.max_memory_reserved(),
            camera_order=key(order),
        )
        save = now()
        splats = {
            "means": g._xyz,
            "scales": g._scaling,
            "quats": g._rotation,
            "sh0": g._features_dc,
            "shN": g._features_rest,
            "opacities": g._opacity.flatten(),
        }
        need(
            all(torch.isfinite(x).all().item() for x in splats.values()),
            "upstream nonfinite",
        )
        f = p / "final.pt"
        torch.save(
            {
                "splats": {k: t.detach().cpu() for k, t in splats.items()},
                "step": 29999,
                "near_plane": 0.01,
            },
            f,
        )
        scene.save(30000)
        detail["checkpoint_write_s"] = now() - save
        detail["states"] = [
            {
                "file": f.name,
                "kind": "native",
                "updates": 30000,
                "seconds": elapsed,
                "near": 0.01,
                "count": len(g._xyz),
                "checkpoint": sha(f),
            }
        ]
        cams = {short(c.image_name): c for c in scene.getTestCameras()}
        names = split_["test"]

        def render(i):
            c = cams[short(names[i])]
            if name == "FastGS":
                return train.render_fastgs(c, g, pipe, bg, opts.mult)["render"]
            return train.render(
                c, g, pipe, bg, separate_sh=train.SPARSE_ADAM_AVAILABLE
            )["render"]

        detail["fps"] = fps(render, len(names))
        detail["render_s"] = 0.0
        detail["views"] = []
        folder = p / "renders"
        folder.mkdir()
        for i, n in enumerate(names):
            start = now()
            image = render(i)
            detail["render_s"] += now() - start
            target = rgb8(cams[short(n)].original_image.permute(1, 2, 0))
            pred = rgb8(image.permute(1, 2, 0))
            detail["views"].append(
                {"name": n, "decoded_rgb_sha256": digest(target.tobytes())}
            )
            Image.fromarray(np.concatenate([target, pred], axis=1)).save(
                folder / f"{i:04}.png", compress_level=2
            )

    # Track the stock camera construction and initialization without changing sampling.
    import scene as scene_module

    original = scene_module.cameraList_from_camInfos
    if dataset is not None:
        dataset["adapt"](scene_module, sparse, split_)
        original = scene_module.cameraList_from_camInfos

    def cameras_timed(*a, **kw):
        start = now()
        cams = original(*a, **kw)
        times["decode_transfer_s"] = times.get("decode_transfer_s", 0) + now() - start
        return cams

    scene_module.cameraList_from_camInfos = cameras_timed
    if name == "Graphdeco":
        train.network_gui.try_connect = lambda: None
    training = instrument(train.training, begin, finish, order.append)
    np.random.seed(42)
    random.seed(42)
    torch.manual_seed(42)
    tick = now()
    training(*args, [], [], [], None, -1, *([False] if name == "FastGS" else []))
    detail.update(times)
    if dataset is None:
        (source / "images").unlink()
    return detail
