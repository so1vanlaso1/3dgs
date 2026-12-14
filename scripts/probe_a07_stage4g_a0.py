"""Reproduce the archived A0 control in a new probe directory. No updates."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import probe_a07_stage4g as p
from probe_a07_stage4g import s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    root = parser.parse_args().out.resolve()
    if root.parent != s.REPO / "results" or not root.name.startswith("a07_stage4g_probe"):
        raise ValueError("Use a completed results/a07_stage4g_probe* directory")
    out = root / "a0"
    if out.exists() or s.read_json(root / "protocol.json")["probe"] != s.sha256(Path(p.__file__)):
        raise ValueError("Existing control or different probe")
    s.d.environment()
    sys.path[:0] = [str(s.REPO), str(s.REPO / "examples")]
    import torch

    with TemporaryDirectory() as tmp:
        r = s.make_runner(Path(tmp) / "setup", s.registration(), "fast")
        try:
            r.trainset.preload_images(num_workers=r.cfg.image_cache_workers)
            b = p.fitting_band(r)
            path = s.A0 / "ckpts/final_post_update.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)["splats"]
            for k, t in r.splats.items():
                t.data = state[k].to(r.device)
            r.cfg.strategy.absgrad = False
            torch.cuda.synchronize()
            tic = perf_counter()
            floor = p.calibrate(r, b)
            torch.cuda.synchronize()
            cost = perf_counter() - tic
            rows = []
            native = s.read_json(s.A0 / "completed.json")["evaluations"][-1]
            sec = s.read_json(p.SOURCE / "summary.json")["archived_a0_seconds"]
            for mode in ["native", "clip", "support"]:
                row = p.evaluate(
                    r,
                    out,
                    s.END,
                    sec + (cost if mode == "support" else 0),
                    mode,
                    b,
                    floor,
                    p.reference(),
                )
                if mode == "native" and any(abs(row[k] - native[k]) >= 1e-5 for k in s.METRICS):
                    raise ValueError("A0 reproduction failed")
                rows.append(
                    dict(
                        arm="a0",
                        band=b,
                        exceptions=int((floor < b).sum()),
                        calibration_seconds=cost,
                        **row,
                    )
                )
                s.write_csv(out / "quality.csv", rows)
            s.write_json(
                out / "source.json",
                {"checkpoint": s.sha256(path), "probe": s.sha256(Path(p.__file__))},
            )
        finally:
            r.writer.close()


if __name__ == "__main__":
    main()
