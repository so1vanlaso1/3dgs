"""One isolated model, scoring pass or extraction per process."""

import sys
import time

from core import EXT, OUT, SCENES, directory, load, need, official_jobs, write


def smoke():
    import quality_4m_triton as triton
    import torch
    from scoring import scorers

    torch.manual_seed(7)
    vals = torch.linspace(-0.1, 0.2, 2051, device="cuda")
    x = torch.nn.Parameter(vals.clone())
    ref = torch.optim.Adam([x], lr=0.001, eps=1e-15, fused=True)
    state = {"exp_avg": torch.zeros_like(x), "exp_avg_sq": torch.zeros_like(x)}
    for i in range(1, 13):
        g = torch.sin(torch.arange(len(x), device="cuda") * 0.1 + i)
        x.grad = g
        ref.step()
        triton.update(vals, g, state, i, 0.001, 1e-15)
        torch.testing.assert_close(x, vals, rtol=1e-5, atol=1e-6)
        for k, value in state.items():
            torch.testing.assert_close(value, ref.state[x][k], rtol=1e-5, atol=1e-6)
    with torch.no_grad():
        rgb = torch.rand((1, 3, 96, 96), device="cuda")
        psnr, ssim, vgg, alex = scorers()
        need(
            float(psnr(rgb, 0.9 * rgb)) > 0 and abs(float(ssim(rgb, rgb)) - 1) < 1e-5,
            "rgb smoke",
        )
        for metric in (vgg, alex):
            need(
                abs(metric(rgb, rgb).item()) < 1e-6 and metric(rgb, 1 - rgb).item() > 0,
                "LPIPS smoke",
            )
    print("Synthetic GPU checks passed", flush=True)


def main(mode, taskid):
    if mode == "external_check":
        import external

        repo, train = external.upstream(taskid)
        for s in SCENES:
            external.arguments(repo, train, taskid, s, repo, repo)
        external.instrument(train.training, None, None, None)
        return
    import torch

    if mode == "smoke":
        return smoke()
    reg = load(OUT / "registration.json")
    job = official_jobs(reg["jobs"])[taskid]
    modes = ("mesh",) if job["protocol"] == "mesh" else ("fit", "score")
    need(mode in modes, "outside seed-42 comparison")
    root = directory(taskid)
    p = root / mode
    fit = root / "fit"
    device = job["device"]
    dev = torch.cuda.get_device_properties(0)
    need(str(dev.uuid) == device and "A6000" in dev.name, "wrong physical device")
    # Establish this worker's CUDA context before the first isolation sample.
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    hardware = {
        "uuid": device,
        "name": dev.name,
        "bytes": dev.total_memory,
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
    }
    write(p / "hardware.json", hardware)
    from quality_4l_engine import monitor

    telemetry = []
    r = None
    start = time.monotonic()
    try:
        with monitor(device, telemetry):
            if mode == "mesh":
                import geometry

                geometry.run(job, p)
            elif mode == "fit":
                if job["method"] in EXT:
                    import external

                    result = external.run(job, p)
                else:
                    import internal

                    r, ident = internal.init(job, p)
                    result = internal.train(job, p, r, ident)
                write(p / "fit.json", result)
            else:
                import scoring

                result = load(fit / "fit.json")
                if job["method"] not in EXT:
                    import internal

                    r, ident = internal.init(job, p)
                    internal.load_pair(r, result, ident)
                scoring.evaluate(job, p, fit, result, r)
    finally:
        if r is not None:
            r.writer.close()
        write(
            p / "monitor.json",
            {
                "seconds": time.monotonic() - start,
                "hardware": hardware,
                "telemetry": telemetry,
            },
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
