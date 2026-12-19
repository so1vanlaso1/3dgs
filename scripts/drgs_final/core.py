"""Common definitions for the registered final campaign. No CUDA imports."""

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "report/DualRangeGS/data"
OUT = Path(os.environ.get("DRGS_OUT", ROOT / "results/drgs_final")).resolve()
CACHE = ROOT / ".cache/drgs_final"
PY = sys.executable
sys.path.insert(0, str(ROOT / "scripts"))


def read(p):
    return Path(p).read_text(encoding="utf-8-sig")


def load(p):
    return json.loads(read(p))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(obj):
    return digest(
        json.dumps(obj, sort_keys=True, default=str, allow_nan=False).encode()
    )


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.part")
    tmp.write_text(
        obj
        if isinstance(obj, str)
        else json.dumps(obj, indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf8",
    )
    tmp.replace(p)


def rows(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(p, items, empty=("status",)):
    import io

    buf = io.StringIO(newline="")
    w = csv.DictWriter(
        buf, list(dict.fromkeys(k for r in items for k in r)) or list(empty)
    )
    w.writeheader()
    w.writerows(items)
    write(p, buf.getvalue())


def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def capture(*cmd):
    return subprocess.check_output(cmd, text=True, cwd=ROOT).strip()


PIN = load(HERE / "frozen.json")
SCENES = (
    "room",
    "bicycle",
    "flowers",
    "kitchen",
    "bonsai",
    "garden",
    "counter",
    "stump",
    "treehill",
)
MESH = ("room", "kitchen", "bonsai")
CORE = ("room", "bicycle", "garden")
METRICS = ("psnr", "ssim", "lpips_vgg", "lpips_alex")
FAST = "44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f"
GRAPH = "54c035f7834b564019656c3e3fcc3646292f727d"
EXT = ("FastGS", "Graphdeco")
VAR = {
    "standard": 15000,
    "no_rms": 15000,
    "no_feature": 14000,
    "no_projection": 14000,
    "no_swap": 12000,
    "single_sh": 12000,
    "fused": 0,
}


def inputs(s):
    return ROOT / "results" / ("a07_4y" if s == "bonsai" else "a07_quality") / "inputs"


def manifest(s):
    return inputs(s) / "datasets" / (s + ".json")


def split(names, protocol):
    need(
        len(names) > 8 and len(names) == len(set(names)),
        "duplicate or short camera manifest",
    )
    train = [v for i, v in enumerate(names) if i % 8]
    r = {"train": train, "test": names[::8]}
    if protocol == "dev":
        r.update(
            train=[v for i, v in enumerate(train) if i % 8], development=train[::8]
        )
    need(
        sum(len(set(v)) for v in r.values())
        == len(set().union(*r.values()))
        == len(names),
        "split overlap",
    )
    return r


def cameras(s, protocol):
    return split([v["name"] for v in load(manifest(s))["views"]], protocol)


def verify_data(s):
    p = manifest(s)
    need(sha(p) == PIN["jobs"][s]["manifest"], p)
    info = load(p)
    base = inputs(s) / s
    need(
        {"cameras.bin", "images.bin", "points3D.bin"} <= info["prepared"].keys(),
        "COLMAP",
    )
    for name, h in info["prepared"].items():
        need(sha(base / "sparse/0" / name) == h, name)
    for v in info["views"]:
        need(sha(base / "images" / v["name"]) == v["sha256"], v["name"])
    for protocol in ("dev", "official"):
        write(OUT / "inputs" / s / (protocol + ".json"), cameras(s, protocol))
    write(OUT / "inputs" / s / "dataset.json", info)
    return len(info["views"])


def task(protocol, s, seed, method):
    return f"{protocol}/{s}/{seed}/{method}"


def directory(t):
    return OUT / "runs" / t


def archive_path(s, seed, m):
    base = ROOT / "results"
    if m == "closeout":
        return base / f"a07_closeout/official/{s}/short"
    if m == "control":
        return base / f"a07_4s/{s}/{seed}/a0"
    if seed == 42 and m == "DRGS":
        return base / f"a07_4ab/{s}/short"
    return (
        base
        / f"a07_4ac/development/{seed}/{s}"
        / {
            "DRGS": "short",
            "standard": "C2_standard_rms",
            "no_rms": "C1_dual",
            "fork": "common",
        }[m]
    )


def archive(s, seed, m, verify=True):
    p = archive_path(s, seed, m)

    def receipt(folder):
        f = folder / "trained.json"
        name = f.relative_to(ROOT / "results").as_posix()
        need(sha(f) == PIN["receipts"][name], f)
        return load(f)

    if not (p / "trained.json").exists():
        return None
    r = receipt(p)
    ident = r["identity"]
    need(
        ident["scene"] == s
        and ident.get("seed", 42) == seed
        and ident["device"] == PIN["jobs"][s]["device"],
        "historical identity",
    )
    files = {"fork.pt" if m == "fork" else "final.pt": r["checkpoint"]}
    if m == "fork":
        files["ema.pt"] = r["ema"]
    if any(not (p / f).is_file() for f in files):
        return None
    if verify:
        for f, h in files.items():
            need(sha(p / f) == h, p / f)
    policy = None
    if m not in ("fork", "control"):
        if not (p / "policy/trained.json").exists():
            return None
        policy = receipt(p / "policy")
        need(policy["checkpoint"] == r["checkpoint"], "wrong policy")
    if m == "DRGS":
        mid = receipt(p.parent / "shared")
        need(mid["checkpoint"] == r["parent"], "wrong 19K fork")
        r["fork15"] = mid["parent"]
    return {"path": str(p), "record": r, "policy": policy}


def scheduled(reuse=None):
    """Official seed-42 comparison. Keep original job records for seal compatibility."""
    jobs = {}
    for scene in SCENES:
        phase = 0 if scene == "room" else 1 if scene in MESH else 6
        for method in ("DRGS", *EXT):
            name = task("official", scene, 42, method)
            if method == "DRGS":
                benchmark = "B01 B02 B03 B05" if scene in MESH else "B02 B03 B05"
                stage = phase
            else:
                benchmark = "B02 B05" if method == "FastGS" else "B03 B05"
                stage = 6 if scene == "room" else 7
            jobs[name] = {
                "task": name,
                "phase": stage,
                "benchmark": benchmark,
                "protocol": "official",
                "scene": scene,
                "seed": 42,
                "method": method,
                "new_updates": 21000 if method == "DRGS" else 30000,
                "source": None,
                "deps": [],
                "device": PIN["jobs"][scene]["device"],
            }
        if scene in MESH:
            for method in ("DRGS", "Graphdeco"):
                name = task("mesh", scene, 42, method)
                jobs[name] = {
                    "task": name,
                    "phase": MESH.index(scene) if method == "DRGS" else 7,
                    "benchmark": "B01",
                    "protocol": "mesh",
                    "scene": scene,
                    "seed": 42,
                    "method": method,
                    "new_updates": 0,
                    "source": None,
                    "deps": [task("official", scene, 42, method)],
                    "device": PIN["jobs"][scene]["device"],
                }
    return dict(sorted(jobs.items(), key=lambda item: item[1]["phase"]))


def official_jobs(registered):
    """Extend older 27-job plans and retain the parent of a historical sealed mesh."""
    expected = scheduled()
    for name, job in expected.items():
        if job["protocol"] == "mesh":
            if name not in registered:
                continue
            archived = task("closeout", job["scene"], 42, "DRGS")
            if job["method"] == "DRGS" and archived in registered:
                old = dict(job, deps=[archived])
                if registered[name] == old:
                    if (directory(archived) / "fit/complete.json").exists():
                        expected[name] = old
                    continue
        need(registered.get(name) == job, "registered job mismatch " + name)
    return expected


def sealed(p, stamp=None, full=True):
    seal = p / "complete.json"
    if not seal.is_file():
        return False
    obj = load(seal)
    need(
        obj["hash"] == key(obj["files"]) and (not stamp or obj["stamp"] == stamp), seal
    )
    for n, (size, h) in obj["files"].items():
        f = p / n
        need(f.stat().st_size == size and (not full or sha(f) == h), f)
    return True


def seal(p, stamp):
    need(not (p / "complete.json").exists(), "already sealed")
    files = {
        f.relative_to(p).as_posix(): (f.stat().st_size, sha(f))
        for f in sorted(p.rglob("*"))
        if f.is_file()
    }
    need(bool(files), "empty evidence")
    write(p / "complete.json", {"files": files, "hash": key(files), "stamp": stamp})


def preserve(p):
    if p.exists():
        dest = OUT / "interrupted" / (p.name + "-" + str(time.time_ns()))
        dest.parent.mkdir(exist_ok=True, parents=True)
        p.rename(dest)
