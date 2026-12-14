"""Run upstream gsplat on the fixed DL3DV benchmark with the A05 scoring protocol."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
from urllib.request import urlopen

import cv2
import numpy as np
import torch

from run_dl3dv_a05 import DATASET_REVISION, METRICS, SPLIT_URL, prepare, write_progress
from iphone_rescan_a05 import load_posed
import stray_painter as painter


def save_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    painter.save_json(temporary, value)
    temporary.replace(path)


@torch.inference_mode()
def score(prepared, checkpoint, output, steps, metric, *, final):
    from gsplat import export_splats
    from skimage.metrics import structural_similarity

    saved = torch.load(checkpoint, map_location="cuda", weights_only=True)
    splats = saved["splats"]
    degree = min((steps - 1) // 1000, 3)
    state = (splats["means"], splats["quats"], splats["scales"].exp(),
             splats["opacities"].sigmoid(), torch.cat((splats["sh0"], splats["shN"]), dim=1))
    size, images, split, views, ks = load_posed(prepared)
    inputs = json.loads((prepared / "inputs.json").read_text())
    rows = []
    for index, frame in zip(split["heldout"], inputs["heldout"], strict=True):
        predicted, _ = painter.render(state, views[index], ks[index], *size, degree)
        predicted = predicted.clamp(0., 1.)
        target = images[index][None] / 255.
        mse = (target - predicted).square().mean().item()
        rows.append({
            "frame": frame, "image": inputs["image_names"][index],
            "psnr_db": -10 * math.log10(max(mse, 1e-12)),
            "ssim": structural_similarity(target[0].cpu().numpy(), predicted[0].cpu().numpy(),
                                          win_size=11, gaussian_weights=True, channel_axis=2,
                                          data_range=1.),
            "lpips_vgg": metric(predicted.permute(0, 3, 1, 2) * 2 - 1,
                                target.permute(0, 3, 1, 2) * 2 - 1).item(),
        })
    output.mkdir(exist_ok=True)
    painter.save_rows(output / "heldout.csv", rows)
    summary = {key: float(np.mean([row[key] for row in rows])) for key in METRICS}
    summary.update(scene=inputs["scene"], heldout_views=len(rows), steps=steps,
                   gaussians=len(splats["means"]))
    if final:
        ply = output / "scene.ply"
        export_splats(**{key: splats[key] for key in
                         ("means", "scales", "quats", "opacities", "sh0", "shN")},
                      save_to=str(ply))
        summary["export"] = {"filename": ply.name, "sha256": painter.sha(ply),
                             "gaussians": len(splats["means"]), "bytes": ply.stat().st_size,
                             "sh_degree": degree}
    save_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", required=True, type=Path, help="Official gsplat checkout")
    parser.add_argument("--stock-python", required=True, type=Path,
                        help="Python with the upstream trainer's dependencies installed")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--scene", action="append", help="Scene hash, repeat for multiple scenes")
    group.add_argument("--all", action="store_true", help="Run the complete 140-scene benchmark")
    parser.add_argument("--steps", type=int, default=52000)
    parser.add_argument("--prepared-root", type=Path,
                        help="Previous batch directory containing <scene>/prepared")
    parser.add_argument("--cache", type=Path, default=Path("results/dl3dv_source"))
    parser.add_argument("--source-root", type=Path, help="Local <scene>/nerfstudio source folders")
    args = parser.parse_args()
    stock = args.upstream.resolve()
    if args.steps < 2 or not args.stock_python.is_file() or not (stock / "examples/simple_trainer.py").is_file():
        parser.error("Require at least two updates, a stock Python executable and an upstream checkout")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=stock, text=True).strip():
        parser.error("The upstream checkout has tracked modifications")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=stock, text=True).strip()
    if not torch.cuda.is_available():
        parser.error("CUDA is required in the benchmark Python environment")
    from lpips import LPIPS

    torch.set_num_threads(min(4, torch.get_num_threads()))
    cv2.setNumThreads(4)
    with urlopen(SPLIT_URL, timeout=60) as source:
        splits = json.load(source)
    scenes = list(splits) if args.all else list(dict.fromkeys(args.scene or [next(iter(splits))]))
    if len(splits) != 140 or any(scene not in splits for scene in scenes):
        parser.error("Require scene hashes from the pinned DL3DV split")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = output / "run.json"
    settings = {
        "trainer": "Upstream gsplat DefaultStrategy", "upstream_revision": revision,
        "steps": args.steps, "scenes": scenes, "split": SPLIT_URL, "dataset_revision": DATASET_REVISION,
        "prepared_root": str(args.prepared_root.resolve()) if args.prepared_root else None,
        "source_root": str(args.source_root.resolve()) if args.source_root else None,
    }
    if config.exists() and json.loads(config.read_text()) != settings:
        parser.error("Existing output uses a different configuration")
    if not config.exists() and any(output.iterdir()):
        parser.error("Choose a fresh output directory")
    save_json(config, settings)
    completed, middle = {}, {}
    metric = None
    worker = Path(__file__).with_name("dl3dv_stock_worker.py").resolve()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["TORCH_EXTENSIONS_DIR"] = str(output.parent / f".gsplat_stock_extensions_{revision[:12]}")
    for scene in scenes:
        folder = output / scene
        folder.mkdir(exist_ok=True)
        prepared = ((args.prepared_root.resolve() / scene) if args.prepared_root else folder) / "prepared"
        if not prepared.exists() and not args.prepared_root:
            prepare(scene, splits[scene], args.cache, args.source_root, prepared, None)
        inputs = json.loads((prepared / "inputs.json").read_text())
        if (inputs["scene"] != scene or inputs["input"] != splits[scene]["input"]
                or inputs["heldout"] != splits[scene]["heldout"]):
            raise ValueError(f"Prepared split differs from the official benchmark for {scene}")
        model = folder / "stock"
        final_checkpoint = model / "final.pt"
        if not final_checkpoint.exists():
            subprocess.run([str(args.stock_python.absolute()), "-u", str(worker), str(stock),
                            str(prepared), str(model), str(args.steps)], cwd=stock, env=env, check=True)
        targets = [(args.steps, final_checkpoint, folder, completed)]
        if args.steps > 30000:
            targets.insert(0, (30000, model / "ckpts/ckpt_30000_rank0.pt", folder / "step_30000", middle))
        for steps, checkpoint, directory, results in targets:
            summary = directory / "summary.json"
            if summary.exists():
                result = json.loads(summary.read_text())
                if (result["scene"] != scene or result["steps"] != steps
                        or result["heldout_views"] != len(inputs["heldout"])
                        or any(not math.isfinite(result[key]) for key in METRICS)):
                    raise ValueError(f"Invalid saved benchmark score: {summary}")
            else:
                if metric is None:
                    metric = LPIPS(net="vgg", version="0.1").eval()
                result = score(prepared, checkpoint, directory, steps, metric.cuda(),
                               final=steps == args.steps)
                metric.cpu()
                torch.cuda.empty_cache()
            results[scene] = result
            print(f"{scene} | {steps} updates | {result['psnr_db']:.4f} dB | "
                  f"SSIM {result['ssim']:.5f} | VGG LPIPS {result['lpips_vgg']:.5f}", flush=True)
        write_progress(output, scenes, completed)
        if middle:
            milestone = output / "step_30000"
            milestone.mkdir(exist_ok=True)
            write_progress(milestone, scenes, middle)
        print(f"Completed {len(completed)}/{len(scenes)} scenes", flush=True)


if __name__ == "__main__":
    main()
