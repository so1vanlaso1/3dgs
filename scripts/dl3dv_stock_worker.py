"""Feed a prepared DL3DV scene to the upstream single-GPU gsplat trainer."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch


class PreparedParser:
    def __init__(self, data_dir, **_):
        self.root = Path(data_dir)
        with np.load(self.root / "cameras.npz") as src:
            self.fit = src["fit"]
            self.heldout = src["heldout"]
            self.camtoworlds = np.linalg.inv(src["views"])
            self.ks = src["ks"]
        rgb = np.load(self.root / "rgb.npy", mmap_mode="r")
        indices = np.concatenate((self.fit, self.heldout))
        if len(self.fit) != 64 or not len(self.heldout) or not np.array_equal(
            np.sort(indices), np.arange(len(rgb))
        ):
            raise ValueError("Expected 64 fit views and disjoint held-out views")
        if rgb.shape[1:] != (544, 960, 3) or rgb.dtype not in (np.float32, np.uint8):
            raise ValueError("Expected the prepared 960×544 RGB images")
        with np.load(self.root / "seeds.npz") as src:
            self.points = src["points"]
            self.points_rgb = src["rgb"].astype(np.float64) * 255
        self.num_cameras = 1
        centers = self.camtoworlds[self.fit, :3, 3]
        self.scene_scale = float(np.linalg.norm(centers - centers.mean(axis=0), axis=1).max())
        if not self.scene_scale > 0 or len(self.points) < 4:
            raise ValueError("Invalid camera scale or insufficient initialization points")


class PreparedDataset:
    def __init__(self, parser, split, **_):
        self.parser = parser
        self.indices = {"train": parser.fit, "val": parser.heldout}[split]
        self.rgb = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        if self.rgb is None:
            self.rgb = np.load(self.parser.root / "rgb.npy", mmap_mode="r")
        index = self.indices[item]
        return {
            "image": torch.from_numpy(self.rgb[index].copy()),
            "camtoworld": torch.from_numpy(self.parser.camtoworlds[index]),
            "K": torch.from_numpy(self.parser.ks[index]),
            "image_id": item,
            "camera_idx": 0,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("steps", type=int)
    args = parser.parse_args()
    checkout = args.upstream.resolve()
    sys.path[:0] = [str(checkout), str(checkout / "examples")]
    import gsplat

    package = Path(gsplat.__file__).resolve()
    if package != checkout / "gsplat" / "__init__.py":
        raise RuntimeError(f"Expected gsplat from {checkout}. Imported {package}.")
    print(f"Stock gsplat imported from {package}", flush=True)
    import simple_trainer as stock

    stock.Parser = PreparedParser
    stock.Dataset = PreparedDataset
    checkpoints = [30001] if args.steps > 30000 else []
    cfg = stock.Config(
        data_dir=str(args.prepared),
        result_dir=str(args.output),
        max_steps=args.steps,
        save_steps=checkpoints,
        eval_steps=[],
        disable_viewer=True,
        disable_video=True,
        strategy=stock.DefaultStrategy(verbose=True),
    )
    runner = stock.Runner(local_rank=0, world_rank=0, world_size=1, cfg=cfg)
    runner.train()
    temporary = args.output / "final.pt.tmp"
    torch.save({"steps": args.steps, "splats": runner.splats.state_dict()}, temporary)
    temporary.replace(args.output / "final.pt")


if __name__ == "__main__":
    main()
