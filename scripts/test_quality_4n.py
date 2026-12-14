"""Synthetic Stage 4N tests. No scene data or CUDA needed."""

import hashlib
import struct
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
from zipfile import ZipFile

import run_quality_4n as q
import torch
from run_a05_mip360 import sha256, write_csv, write_json
from test_quality_4m import fake_eval

n = q.engine


def dummy():
    params = torch.nn.ParameterDict({k: torch.ones(1) for k in n.bench.GROUPS})
    opts = {k: torch.optim.Adam([p], lr=0.001, fused=True) for k, p in params.items()}
    for k, p in params.items():
        opts[k].state[p] = {
            "exp_avg": torch.zeros_like(p),
            "exp_avg_sq": torch.zeros_like(p),
            "step": torch.tensor(12000.0),
        }
    return NS(
        splats=params,
        optimizers=opts,
        base_lr=dict.fromkeys(opts, 0.001),
        cfg=NS(),
        trainset=range(120),
        order=[i % 120 for i in range(30000)],
        device="cpu",
        reset_steps=[3000, 6000],
        strategy_state={"growth_history": []},
        scene=NS(validate=lambda: None, component_index=torch.zeros(1, dtype=torch.long)),
        lineage=NS(ids=torch.tensor([0]), birth=torch.tensor([-1]), next_id=1),
        restore_random_state=lambda: None,
        scheduler=torch.optim.lr_scheduler.ExponentialLR(opts["means"], 0.99),
    )


def cpu_update(p, g, state, t, lr, eps):
    first, second = state["exp_avg"], state["exp_avg_sq"]
    first.lerp_(g, 0.1)
    second.mul_(0.999).addcmul_(g, g, value=0.001)
    p.addcdiv_(first, second.sqrt().div_((1 - 0.999**t) ** 0.5).add_(eps), value=-lr / (1 - 0.9**t))


def fake_backward(r, i):
    for p in r.splats.values():
        p.grad = torch.full_like(p, (i % 3) * 0.25)
    return torch.tensor(0.25)


class Tests(unittest.TestCase):
    def test_rates_and_updates(self):
        self.assertAlmostEqual(n.position("position", 12000), 0.15848931924611134)
        self.assertAlmostEqual(n.position("triton", 19177), 0.01)
        with self.assertRaises(ValueError):
            n.position("position", 19178)
        ref, alt, slow = dummy(), dummy(), dummy()
        with patch.dict(sys.modules, quality_4m_triton=NS(update=cpu_update)):
            for arm, r in zip(q.ARMS, (ref, alt, slow), strict=True):
                steps = n.clocks(r)
                for i in range(12000, 12012):
                    fake_backward(r, i)
                    n.apply(r, arm, i, steps)
                self.assertEqual(n.clocks(r), dict.fromkeys(n.bench.GROUPS, 12012))
            for k in ref.splats:
                torch.testing.assert_close(ref.splats[k], alt.splats[k])
                if k != "means":
                    torch.testing.assert_close(alt.splats[k], slow.splats[k], rtol=0, atol=0)
            self.assertLess(slow.splats["means"].item(), alt.splats["means"].item())
            ref.optimizers["means"].param_groups[0]["weight_decay"] = 1
            with self.assertRaises(ValueError):
                n.clocks(ref)

    def test_screen(self):
        base = {"psnr": 20.0, "ssim": 0.8, "lpips_vgg": 0.2}
        control = {p + k: v for p in ("trainer_", "png_") for k, v in base.items()}
        baseline = {"seconds": 100, "rows": dict.fromkeys(q.j.MODES, base)}

        def pair(arm, t, ssim, vgg):
            metric = dict(base, training_seconds=t, ssim=ssim, lpips_vgg=vgg)
            rec = {
                "arm": arm,
                "updates": n.END,
                "seconds": t,
                "prefix_seconds": 30,
                "rows": {"clip": metric},
                "blocks": [{"seconds": (t - 30) / 8}] * 8,
            }
            return rec, dict(control, trainer_ssim=ssim, trainer_lpips_vgg=vgg)

        records = {
            "fused": pair("fused", 60, 0.8, 0.2),
            "triton": pair("triton", 54, 0.8, 0.2),
            "position": pair("position", 54, 0.801, 0.199),
        }

        def score():
            return q.summary([x for s in q.A0 for x in q.compare(s, records, control, baseline)])

        result = score()
        self.assertEqual(result["strict_pass_both"], [])
        self.assertTrue(result["optimizer_followup"] and result["position_followup"])
        records["triton"] = pair("triton", 54, 0.802, 0.201)
        self.assertFalse(score()["optimizer_followup"] or score()["position_followup"])
        records["triton"] = pair("triton", 59, 0.8, 0.2)
        self.assertFalse(score()["optimizer_followup"])

    def test_simulated_pipeline(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(q, "OUT", Path(tmp) / "n"),
            patch.object(q.prior, "OUT", Path(tmp) / "m"),
            patch.object(q.l, "OUT", Path(tmp) / "l"),
            patch.object(q.k, "OUT", Path(tmp) / "k"),
            patch.object(q.j, "ROOT", Path(tmp) / "quality"),
            patch.object(q.a.stage, "A06_ARCHIVE", Path(tmp) / "input"),
            patch.object(torch.cuda, "get_rng_state", lambda device: torch.tensor([0])),
            patch.object(torch.cuda, "get_device_properties", lambda i: NS(uuid="mock")),
            patch.object(torch.cuda, "synchronize", lambda: None),
            patch.object(torch.cuda, "reset_peak_memory_stats", lambda: None),
            patch.object(torch.cuda, "max_memory_allocated", lambda: 10),
            patch.object(n.l, "monitor", lambda *_: nullcontext()),
            patch("builtins.print"),
        ):
            for path in (q.OUT, q.prior.OUT, q.k.OUT, q.l.OUT):
                write_json(path / "registration.json", {})
            write_csv(q.prior.OUT / "benchmark.csv", [])
            write_json(q.j.ROOT / "protocol.json", {})
            controls = []
            for s in q.A0:
                root = q.OUT / s
                write_json(q.k.OUT / s / "prefix/completed.json", {})
                r = dummy()
                ident = {
                    "band": 0.5,
                    "device": s,
                    "order": hashlib.sha256(struct.pack("<30000q", *r.order)).hexdigest(),
                }
                write_json(root / "camera_order.json", r.order)
                write_json(
                    q.a.stage.A06_ARCHIVE / "datasets" / f"{s}.json",
                    {"views": [{"name": str(i)} for i in range(8)]},
                )
                write_json(root / "development_split.json", q.a.split_for(s))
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
                controls.append(dict(arm="full_prefix", scene=s, plane="clip", **view))
                loss = torch.tensor(0.1)

                def visit(r, i, loss=loss):
                    if i >= 600 and i % 100 == 0:
                        r.strategy_state["growth_history"].append(
                            {
                                "step": i,
                                "before": 1,
                                "after": 1,
                                "added": 0,
                                "pruned": 0,
                                "recycled": 0,
                            }
                        )
                    return loss

                def suffix(r, policy, i, ema, visit=visit):
                    policy.counts["full"] += 1
                    return visit(r, i)

                with patch.object(n.a.s, "visit", visit), patch.object(n.e, "suffix", suffix):
                    n.prefix(r, root, ident, sha256(q.OUT / "registration.json"), 0.01)
                shared = q.check_shared(root)
                self.assertEqual(q.status(root, "triton", shared), (None, False))

                class Timer:
                    def __call__(self, k):
                        pass

                    def result(self):
                        return {k + "_ms": 1.0 for k in n.bench.GROUPS}

                with (
                    patch.object(n, "backward", fake_backward),
                    patch.object(n.l, "Timer", Timer),
                    patch.dict(sys.modules, quality_4m_triton=NS(update=cpu_update)),
                ):
                    errors = n.preflight(r, root, shared)
                    self.assertEqual(len(errors), 12)

                def apply(r, arm, i, steps):
                    if i == n.START:
                        assert r.splats["means"].item() == 1.0
                    for k in steps:
                        steps[k] += 1
                        if i == n.END - 1:
                            r.optimizers[k].state[r.splats[k]]["step"].fill_(steps[k])

                with (
                    patch.object(n, "apply", apply),
                    patch.object(n, "backward", lambda *_: torch.tensor(0.1)),
                ):
                    for arm in q.ARMS:
                        n.train(r, root, arm, shared, errors)
                        self.assertFalse(q.status(root, arm, shared)[1])
                        fake_eval(root / arm, view, metrics)
                        self.assertTrue(q.status(root, arm, shared)[1])
            for name in ("views", "scenes"):
                write_csv(q.k.OUT / (name + ".csv"), controls)
            self.assertFalse(q.report()["strict_pass_both"])
            with ZipFile(q.OUT / "review_4n.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertIn("garden/position/replay.json", z.namelist())
                self.assertFalse(any(p.endswith(".pt") for p in z.namelist()))
            (q.OUT / "garden/shared/ema.pt").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                q.report()
