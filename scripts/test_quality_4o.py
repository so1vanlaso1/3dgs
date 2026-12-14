"""Stage 4O CPU tests with tiny tensors and synthetic development receipts."""

import hashlib
import struct
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile

import run_quality_4o as q
import torch
from run_a05_mip360 import sha256, write_csv, write_json
from test_quality_4m import fake_eval
from test_quality_4n import cpu_update, dummy, fake_backward

o = q.engine


def data(i):
    image = torch.arange(16).repeat(16, 1).unsqueeze(-1).expand(-1, -1, 3)
    return {
        "image_id": i,
        "image": (image * 15).byte(),
        "K": torch.eye(3),
        "camtoworld": torch.eye(4),
    }


def simulate(r, start, end, prior, step):
    # Skip most model work, retaining real callbacks and receipt boundaries.
    if start:
        step(start)
        for k, opt in r.optimizers.items():
            opt.state[r.splats[k]]["step"].fill_(end - 1)
        # Run the final update with the matching counter.
        step(end - 1)
    elif end == o.START:
        for i in sorted(set(range(600, end, 100)) | set(o.CHECKS)):
            step(i)
    else:
        for i in range(600, end, 100):
            step(i)
    blocks = [
        {
            "start": i,
            "end": min(i + 1000, end),
            "seconds": 1,
            "gaussians": 1,
            "cumulative": prior + idx + 1,
        }
        for idx, i in enumerate(range(start, end, 1000))
    ]
    return {
        "seconds": blocks[-1]["cumulative"],
        "blocks": blocks,
        "telemetry": [],
        "peak_bytes": 10,
    }


def grow(r, i):
    r.strategy_state["growth_history"].append(
        {"step": i, "before": 1, "after": 1, "added": 0, "pruned": 0, "recycled": 0}
    )


def example(root, s):
    r = dummy()
    r.trainset = [data(i) for i in range(6)]
    r.order = [i % 6 for i in range(30000)]
    r.cfg.strategy = NS(
        _grow_gs=lambda p, opt, state, i, scene: grow(r, i), _prune_gs=lambda *a, **kw: None
    )
    r.check_camera = lambda i, cam: None
    r.strategy_state.update(grad2d=torch.ones(1), count=torch.ones(1))
    ident = {
        "band": 0.5,
        "device": s,
        "order": hashlib.sha256(struct.pack("<30000q", *r.order)).hexdigest(),
    }
    write_json(
        q.a.stage.A06_ARCHIVE / "datasets" / f"{s}.json",
        {"views": [{"name": str(i)} for i in range(8)]},
    )
    for path in (root, root / "matched"):
        write_json(path / "camera_order.json", r.order)
        write_json(path / "development_split.json", q.a.split_for(s))
    return r, ident


class Tests(unittest.TestCase):
    def test_signal(self):
        x = data(0)["image"][None].float() / 255
        flat = torch.full_like(x, 0.5)
        signal = o.correction(0.5 * x + 0.25, x)
        self.assertGreater(signal.abs().mean().item(), 0)
        self.assertLessEqual(signal.abs().amax().item(), 6 / 255 + 1e-7)
        for pred, target in ((x, x), (flat, x), (x, flat), (1 - x, x), (1.2 * x, x)):
            torch.testing.assert_close(
                o.correction(pred, target), torch.zeros_like(signal), atol=1e-6, rtol=0
            )
        with patch.object(torch.cuda, "synchronize", lambda: None):
            bad = data(0)
            bad["image"] = bad["image"].float()
            with self.assertRaises(ValueError):
                o.cache_views(NS(trainset=[bad], device="cpu"))

    def test_optimizer(self):
        # Load PyTorch's lazy optimizer dependencies outside the modules patch.
        dummy()
        with patch.dict(sys.modules, quality_4m_triton=NS(update=cpu_update)):
            for i in (0, 600, *o.CHECKS, 11999):
                r = dummy()
                for k, opt in r.optimizers.items():
                    opt.state[r.splats[k]]["step"].fill_(i)
                fake_backward(r, i)
                row = o.prefix_update(r, i)
                self.assertEqual(row is not None, i in o.CHECKS)
                self.assertEqual(set(o.n.clocks(r).values()), {i + 1})
                self.assertAlmostEqual(
                    r.optimizers["means"].param_groups[0]["lr"], 0.001 * 0.01 ** (i / 30000)
                )
            with self.assertRaises(ValueError):
                o.prefix_update(r, 601)
            self.assertGreater(o.rates(11999)[0], o.n.position("position", 12000))

    def test_gate(self):
        rows = [
            {"scene": s, "arm": t, "quality_pass": True, "speed_pass": True, "passed": (i == j)}
            for i, s in enumerate(q.A0)
            for j, t in enumerate(q.ARMS)
        ]
        self.assertEqual(q.summary(rows)["strict_pass_both"], [])
        rows[3]["passed"] = True
        self.assertEqual(q.summary(rows)["strict_pass_both"], ["plain"])
        with self.assertRaises(ValueError):
            q.summary(rows[:-1])

    def test_lanes(self):
        with patch.object(q, "run_logged") as call, patch("builtins.print"):
            q.launch((["garden"], {"CUDA_VISIBLE_DEVICES": "GPU-X", "OMP_NUM_THREADS": "32"}))
            self.assertEqual(call.call_count, 2)
            for j, args in enumerate(call.call_args_list):
                self.assertEqual("--matched" in args.args[0], bool(j))
                self.assertEqual(args.args[1]["CUDA_VISIBLE_DEVICES"], "GPU-X")

    def test_pipeline(self):
        def update(r, i):
            if i in o.CHECKS:
                return {"step": i, "camera": r.order[i], "parameter_abs": 0, "moment_rel": 0}

        def apply(r, arm, i, steps):
            self.assertEqual(arm, "position")
            for k, p in r.splats.items():
                steps[k] = i + 1
                self.assertTrue(torch.isfinite(p.grad).all())
                p.grad = None
                r.optimizers[k].state[p]["step"].fill_(i + 1)

        def render(r, d):
            return d["image"][None].float() / 510 + sum(r.splats.values()) / 24

        with (
            TemporaryDirectory() as tmp,
            patch.object(q, "OUT", Path(tmp) / "o"),
            patch.object(q.prior, "OUT", Path(tmp) / "n"),
            patch.object(q.prior.prior, "OUT", Path(tmp) / "m"),
            patch.object(q.j, "ROOT", Path(tmp) / "quality"),
            patch.object(q.a.stage, "A06_ARCHIVE", Path(tmp) / "inputs"),
            patch.object(torch.cuda, "get_rng_state", lambda device: torch.tensor([0])),
            patch.object(torch.cuda, "synchronize", lambda: None),
            patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None),
            patch.object(torch.cuda, "max_memory_allocated", lambda: 10),
            patch.object(o.n, "run_blocks", simulate),
            patch.object(o, "prefix_update", update),
            patch.object(o.a.s, "refine", lambda r, i: grow(r, i) if i % 100 == 0 else None),
            patch.object(o.a.s.g, "compute", lambda *a, **kw: (torch.tensor(0.1),)),
            patch.object(o.a, "baseline", grow),
            patch.object(o, "render", render),
            patch.object(o.n, "apply", apply),
            patch("builtins.print"),
        ):
            for path in (q.OUT, q.prior.OUT, q.prior.prior.OUT):
                write_json(path / "registration.json", {})
            write_json(q.j.ROOT / "protocol.json", {})
            write_csv(q.prior.OUT / "comparisons.csv", [])
            controls = []
            h = sha256(q.OUT / "registration.json")
            for s in q.A0:
                root = q.OUT / s
                r, ident = example(root, s)
                metrics = {"psnr": 20.0, "ssim": 0.8, "lpips_vgg": 0.2}
                write_json(
                    q.j.ROOT / s / "a0/completed.json",
                    {"identity": ident, "seconds": 100, "rows": dict.fromkeys(q.j.MODES, metrics)},
                )
                view = dict(
                    view="1",
                    target="hash",
                    **{b + x: 1 for b in q.j.BINS for x in ("_pixels", "_sum")},
                    **{
                        p + k: v
                        for p in ("trainer_", "png_", "original_")
                        for k, v in metrics.items()
                    },
                )
                controls.append(dict(arm="position", scene=s, plane="clip", **view))
                cache, transfer = o.cache_views(r)
                o.prefix(r, root, ident, h, 0.02, cache, transfer)
                shared = q.check_shared(root)
                for arm in q.ARMS:
                    self.assertEqual(q.status(root, arm, shared), (None, False))
                    o.train(r, root, arm, shared, cache)
                    self.assertFalse(q.status(root, arm, shared)[1])
                    fake_eval(root / arm, view, metrics)
                    self.assertTrue(q.status(root, arm, shared)[1])
                r.strategy_state["growth_history"] = []
                o.matched(r, root / "matched", ident, h)
                fake_eval(root / "matched", view, metrics)
                self.assertTrue(q.status(root, "matched")[1])
            for name in ("views", "scenes"):
                write_csv(q.prior.OUT / (name + ".csv"), controls)
            self.assertEqual(q.report()["strict_pass_both"], [])
            with ZipFile(q.OUT / "review_4o.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertIn("garden/contrast/replay.json", z.namelist())
                self.assertIn("bicycle/matched/trained.json", z.namelist())
                self.assertFalse(any(p.endswith(".pt") for p in z.namelist()))
            (root / "matched/completed.json").write_text("{}")
            with self.assertRaises(ValueError):
                q.report()
            (root / "shared/ema.pt").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                q.check_shared(root)
