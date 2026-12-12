"""No-update experiment on the relative effect of native and sampled SSIM."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import a07_stage3d as d
from a07_stage3d import REPO, BRIDGE, START, END, stage, read_json, sha256, write_csv


@contextmanager
def bridge_runner(root, plan):
    for directory in (REPO, REPO / "examples"):
        sys.path.insert(0, str(directory))
    import torch
    from a05_mip360_worker import Config

    old = plan["previous"]
    spec = old["spec"]
    if (str(torch.cuda.get_device_properties(0).uuid) != spec["device_uuid"]
            or torch.__version__ != spec["torch"] or torch.version.cuda != spec["cuda"]):
        raise RuntimeError("GPU or runtime changed")
    strategy_type, runner_type = stage.worker_types()
    cfg = read_json(Path(spec["config"]))
    cfg.update(strategy=strategy_type(**cfg["strategy"]), data_dir=spec["data"],
               result_dir=str(root / "setup"), record_experiment=False, timed_eval_seconds=[])
    runner = runner_type(Config(**cfg), "a3", spec, old["prefix_runner_sha256"])
    try:
        if (sha256(runner.output / "camera_order.json") != old["order_sha256"]
                or sha256(runner.output / "development_split.json") != old["split_sha256"]):
            raise RuntimeError("Camera order or split changed")
        state = stage.load_fork(BRIDGE / "fork.pt")
        if state["next_step"] != START or len(state["ids"]) != plan["bridge"]["gaussians"]:
            raise ValueError("Incorrect starting state")
        for k, p in runner.splats.items():
            p.data = state["splats"][k].to(runner.device)
        runner.scene.component_index = state["component_index"].to(runner.device)
        runner.scene.validate()
        sched = torch.optim.lr_scheduler.ExponentialLR(runner.optimizers["means"], .01 ** (1 / END))
        for k, opt in runner.optimizers.items():
            opt.load_state_dict(state["optimizers"][k])
        sched.load_state_dict(state["schedulers"][0])
        ids, birth = state["ids"], state["birth"]
        del state
        runner.trainset.preload_images(num_workers=runner.cfg.image_cache_workers)
        yield runner, sched, ids, birth
    finally:
        runner.writer.close()


def probe(runner, folder):
    import torch
    from gsplat.losses import ssim_loss

    # For each parameter group compute the Gram matrix of native L1, native
    # D-SSIM, four-phase mean L1 and four-phase mean D-SSIM gradients.
    rows = []
    for index in range(0, d.CAMERAS, 3):
        data = runner.trainset[index]
        basis = {k: [] for k in runner.splats}
        for phase in (-1, 0, 1, 2, 3):
            if phase == -1:
                k, image = data["K"], data["image"]
            else:
                k, image = d.phase_camera(data, phase)
            target = image[None].to(runner.device).float() / 255
            # The rasterizer backward modifies saved buffers. Re-render for each loss.
            for i in range(2):
                pred, _, _ = runner.stage.render(
                    runner.scene.id, camtoworlds=data["camtoworld"][None].to(runner.device),
                    Ks=k[None].to(runner.device), width=image.shape[1], height=image.shape[0],
                    sh_degree=3, eps2d=.3 if phase < 0 else .075,
                    near_plane=runner.cfg.near_plane, far_plane=runner.cfg.far_plane)
                loss = ((pred - target).abs().mean() if not i else
                        ssim_loss(pred.movedim(3, 1), target.movedim(3, 1)))
                runner.splats.zero_grad(set_to_none=True)
                loss.backward()
                for name, p in runner.splats.items():
                    g = p.grad.flatten()
                    if phase <= 0:
                        basis[name].append(g)
                    else:
                        basis[name][2 + i].add_(g)
        for name, vectors in basis.items():
            for v in vectors[2:]:
                v.mul_(.25)
            dots = torch.stack([torch.dot(a, b) for a in vectors for b in vectors])
            if not torch.isfinite(dots).all():
                raise ValueError("Invalid gradients")
            rows.append(dict(camera=index, group=name,
                             **{f"g{i}": v for i, v in enumerate(dots.tolist())}))
        del basis, vectors
        runner.splats.zero_grad(set_to_none=True)
    write_csv(folder / "gradient_basis.csv", rows)


if __name__ == "__main__":
    d.environment()
    folder = REPO / "results/a07_stage3e_probe"
    with d.lock(folder / ".probe.lock"), TemporaryDirectory() as tmp:
        with bridge_runner(Path(tmp), d.controls()) as (runner, sched, ids, birth):
            probe(runner, folder)
