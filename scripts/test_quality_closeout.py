"""CPU-only closeout checks. No dataset or GPU needed."""

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import run_quality_closeout as run


class Closeout(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        ref = patch.object(run, "OUT", self.root)
        ref.start()
        self.addCleanup(ref.stop)

    def test_freeze(self):
        prior = self.root / "dev"
        prior.mkdir()
        run.write_json(prior / "freeze.json", {"winner": None})
        (prior / "comparisons.csv").write_bytes(b"prior")
        pins = {"comparisons.csv": run.sha256(prior / "comparisons.csv")}
        old = {k: {} for k in ("common", "configs", "profiles", "devices")}
        with (
            patch.object(run.ad, "OUT", prior),
            patch.object(run.ac, "OUT", prior),
            patch.object(run, "PINS", pins),
            patch.object(run.ad, "verify", return_value=({"runtime": {}}, old)),
            patch.object(run.y, "SCENES", ()),
        ):
            state = run.prepare(True)
            self.assertEqual(state, run.prepare(False))
            self.assertFalse(state[-1]["development_pass"])
            self.assertEqual(
                run.official.chain(state[-1]["winner"]),
                ["shared", "common", "trunk", "short"],
            )
            self.assertIsNone(run.read_json(prior / "freeze.json")["winner"])
            (self.root / "comparisons.csv").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                run.prepare(True)

    def test_export(self):
        root = self.root
        for n in ("registration.json", "freeze.json", "comparisons.csv"):
            (root / n).write_text("test")
        (root / "renders").mkdir()
        for i in (0, 13, 26, 15, 29):
            (root / "renders" / f"{i:04}.png").write_bytes(b"pair")
        digest = run.sha256(root / "renders" / "0000.png")
        for i, s in enumerate(run.y.SCENES):
            scene = root / "official" / s
            (scene / "score").mkdir(parents=True)
            refs = [
                {"pair_sha256": digest, "view": str(v)} for v in range(27 if i else 30)
            ]
            run.write_json(scene / "score/replay.json", refs)
            run.write_json(scene / "hardware.json", {"uuid": s})
            for n in ("shared", "common", "tail/shared", "short"):
                (scene / n).mkdir(parents=True)
                run.write_json(
                    scene / n / "trained.json",
                    {
                        "telemetry": [],
                        "updates": 1,
                        "gaussians": 1,
                        "seconds": 1,
                        "peak_bytes": 1,
                    },
                )
            run.examples(scene, refs, root)
        reg = {"devices": {s: s for s in run.y.SCENES}}
        with patch.object(run.official, "report", return_value={"mean": {}}):
            run.report(reg, {})
            with zipfile.ZipFile(root / "review_closeout.zip") as z:
                self.assertEqual(sum(n.endswith(".png") for n in z.namelist()), 27)
                self.assertEqual(len(z.read("views.csv").splitlines()), 247)
            (scene / "examples" / "0000.png").write_bytes(b"tamper")
            with self.assertRaises(ValueError):
                run.report(reg, {})


if __name__ == "__main__":
    unittest.main()
