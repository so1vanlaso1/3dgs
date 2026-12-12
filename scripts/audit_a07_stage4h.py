"""Verify saved 4H checkpoints and produce paired per-view and 4G cost diagnostics on CPU."""

import argparse
import math
from pathlib import Path

import a07_stage4h as h
import torch
from a07_stage4 import read_json, sha256, write_csv, write_json


def diagnostics():
    rows = h.s.stage.csv_rows(h.SOURCE / "blocks.csv")
    decisions = read_json(h.SOURCE / "decisions.json")
    u, r = (decisions[a] for a in h.g.ARMS)
    anchors = [x for x in r if "damage" in x]
    return {
        "anchors": len(anchors),
        "zero_damage": sum(max(x["damage"]) == 0 for x in anchors),
        "changed_visits": sum(
            (x["phase"] == -1) != (y["phase"] == -1) for x, y in zip(u, r, strict=True)
        ),
        "anchor_seconds": {
            arm: sum(
                float(x["seconds"])
                for x in rows
                if x["arm"] == arm and int(x["start"]) in range(h.g.FIRST, h.g.POLISH, 6 * h.g.N)
            )
            for arm in h.g.ARMS
        },
    }


def views(folder):
    return {
        x["name"]: {k: float(x[k]) for k in h.s.METRICS}
        for x in h.s.stage.csv_rows(folder / "stats" / f"views_{h.g.END:05}.csv")
    }


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def verify(out):
    _, run, ref, a0, filtered, seconds = h.inputs()
    protocol = read_json(out / "protocol.json")
    if protocol["source"] != h.RECEIPT or protocol["script"] != sha256(Path(h.__file__)):
        raise ValueError("Different source or runner")
    report = read_json(out / "summary.json")
    pairs = []
    for arm in h.g.ARMS:
        state = load(h.SOURCE / arm / "end/final.pt")
        root = out / arm
        if sha256(root / "mass.pt") != report[arm]["mass_sha256"]:
            raise ValueError("Different visibility record")
        mass = load(root / "mass.pt")
        times = run["evaluations"][arm]
        before = views(h.SOURCE / arm / "native")
        clipped = views(h.SOURCE / arm / "end")
        h.s.check_views(root / "native", times["original_plane"], ref)
        for mode in ("visible", "balance", "soft"):
            receipt = report[arm][mode]
            folder = root / mode
            if sha256(folder / "final.pt") != receipt["sha256"]:
                raise ValueError("Different checkpoint")
            actual = load(folder / "final.pt")
            expected = h.convert(state, mass["near"], mass["far"], 0.01, mode)
            for key in ("step", "near_plane", "ids", "birth", "splats"):
                if key == "splats":
                    for name, t in expected[key].items():
                        if mode == "soft" and name == "opacities":
                            torch.testing.assert_close(
                                t.sigmoid(), actual[key][name].sigmoid(), rtol=1e-5, atol=2e-7
                            )
                        else:
                            torch.testing.assert_close(t, actual[key][name], rtol=0, atol=0)
                else:
                    torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
            row = read_json(folder / "native/stats" / f"metrics_{h.g.END:05}.json")
            h.s.check_views(folder / "native", row, ref)
            if (
                row["gaussians"] != len(actual["ids"])
                or not 0
                < report[arm]["visibility_seconds"]
                <= row["training_seconds"] - times["end"]["training_seconds"]
                < math.inf
            ):
                raise ValueError("Invalid population or time")
            results = h.screen(row, a0, filtered, seconds)
            if any(receipt[k] != v for k, v in results.items()):
                raise ValueError("Screen differs")
            for name, metrics in views(folder / "native").items():
                pairs.append(
                    {
                        "arm": arm,
                        "mode": mode,
                        "name": name,
                        **metrics,
                        **{
                            f"vs_{label}_{k}": v
                            for label, base in (("original", before), ("clipped", clipped))
                            for k, v in h.s.delta(metrics, base[name]).items()
                        },
                    }
                )
            print(arm, mode, results["native_screen_pass"])
    write_csv(out / "paired_views.csv", pairs)
    write_json(out / "stage4g_diagnostics.json", diagnostics())


def verify_peak(out):
    import probe_a07_stage4h_peak as peak

    _, run, ref, a0, filtered, seconds = h.inputs()
    protocol = read_json(out / "protocol.json")
    receipt = read_json(out / "summary.json")
    if (
        protocol["source"] != h.RECEIPT
        or protocol["conversion"] != sha256(Path(h.__file__))
        or protocol["runner"] != sha256(Path(peak.__file__))
        or receipt["mass"] != sha256(out / "mass.pt")
        or receipt["model"] != sha256(out / "final.pt")
    ):
        raise ValueError("Peak source or output changed")
    state = load(h.SOURCE / "uniform/end/final.pt")
    mass = load(out / "mass.pt")
    model = load(out / "final.pt")
    expected = h.convert(state, mass["near"], mass["far"], 0.01, "soft")
    # CPU and CUDA may round logits differently. Compare effective opacity.
    for data in (model, expected):
        data["splats"]["opacities"] = data["splats"]["opacities"].sigmoid()
    torch.testing.assert_close(
        model["splats"].pop("opacities"), expected["splats"].pop("opacities"), rtol=1e-5, atol=2e-7
    )
    torch.testing.assert_close(model, expected, rtol=0, atol=0)
    row = read_json(out / "native/stats" / f"metrics_{h.g.END:05}.json")
    h.s.check_views(out / "native", row, ref)
    results = h.screen(row, a0, filtered, seconds)
    t = run["evaluations"]["uniform"]["end"]["training_seconds"]
    if (
        row["gaussians"] != len(model["ids"])
        or not receipt["calibration"] > 0
        or not math.isclose(row["training_seconds"], t + receipt["calibration"])
        or any(receipt[k] != v for k, v in results.items())
    ):
        raise ValueError("Invalid peak result")
    print("uniform peak", results["native_screen_pass"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--peak", type=Path)
    torch.set_num_threads(5)
    args = parser.parse_args()
    verify(args.output.resolve())
    if args.peak:
        verify_peak(args.peak.resolve())
