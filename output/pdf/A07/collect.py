"""From repository root, .venv/Scripts/python output/pdf/A07/collect.py [downloads]"""

from pathlib import Path
import hashlib, sys, io, csv, json, zipfile, shutil

if not __debug__:
    raise RuntimeError("Enable assertions to audit the archive")
D = Path(__file__).resolve().parent / "data"
D.mkdir(exist_ok=True)
home = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads"


def j(n):
    return json.loads(z.read(n))


def c(n):
    return list(csv.DictReader(io.StringIO(z.read(n).decode("utf-8-sig"))))


def save(n, rows):
    with (D / n).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


historical = []
paired = []
resources = {}
for stage, pin in [
    ("4ac", "d1ffcfbffbf90e5ea9efee27e383b7de5596e0985bb4060b627cb47ef51031e3"),
    ("4ad", "dcdbe25f147ef1ec4a29f3576c2722e6e88bfbfed0d4fc1f4ce4cd48b52271c3"),
]:
    f = home / f"review_{stage}.zip"
    assert hashlib.sha256(f.read_bytes()).hexdigest() == pin
    z = zipfile.ZipFile(f)
    ns = z.namelist()
    assert z.testzip() is None and len(ns) == len(set(ns))
    import pathlib, sys, math

    sys.path.insert(0, "scripts")
    import run_quality_4ac as a

    reg = j("registration.json")

    def digest(b):
        return hashlib.sha256(b).hexdigest()

    import run_quality_4ad as ad

    is_ad = reg["stage"] == "4AD"
    for p, h in (
        reg["sources"]
        if is_ad
        else dict(reg["sources"], **{"run_quality_4ac.py": reg["runner"]})
    ).items():
        assert (
            digest(pathlib.Path("scripts", p).read_bytes().replace(b"\r\n", b"\n")) == h
        ), p
    for p in ("comparisons", "registration"):
        assert (
            digest(z.read(p + (".csv" if p == "comparisons" else ".json")))
            == j("freeze.json")[p]
        )
    for p in ns:
        if p.endswith("trained.sha256"):
            assert digest(z.read(p[:-6] + "json")) == z.read(p).decode()
        if p.endswith("complete.sha256"):
            r = p[:-15]
            h = hashlib.sha256()
            for n in sorted(
                n for n in ns if n.startswith(r) and n.endswith((".json", ".csv"))
            ):
                h.update(n[len(r) :].encode())
                h.update(z.read(n))
            assert h.hexdigest() == z.read(p).decode(), p
    print("seals passed")
    control = c("controls/a07_4j/views.csv")
    allrecords = c("comparisons.csv")
    new = []
    nviews = 0
    for row in allrecords:
        if row["policy"] != "adaptive":
            continue
        s, i, arm = row["scene"], int(row["seed"]), row["arm"]
        if is_ad and arm in [a.REFERENCE, a.LONG]:
            (orig,) = [
                r
                for r in c("controls/a07_4ac/comparisons.csv")
                if all(r[k] == row[k] for k in ["arm", "scene", "seed", "policy"])
            ]
            assert all(
                row[k] == v or float(row[k] or 0) == float(v or 0)
                for k, v in orig.items()
            )
            continue
        name = a.ARM.get(arm, arm)
        root = f"development/{i}/{s}/{name}/"
        if root + "trained.json" not in ns:
            root = f"controls/a07_4ab/{s}/{name}/"
        tr = j(root + "trained.json")
        pol = j(root + "policy/trained.json")
        assert (
            pol["checkpoint"] == tr["checkpoint"]
            and pol["decision"]["source"] == a.x.decide(pol["scores"])["source"]
        )
        if i != 42 or s == "bonsai":
            ctrl = f"controls/a07_4s/{s}/{i}/" if i != 42 else "controls/a07_4y/bonsai/"
            refs = j(ctrl + "a0/replay.json")
            base = j(ctrl + "a0/completed.json")
        else:
            refs = {
                n: [
                    r
                    for r in control
                    if r["scene"] == s and r["plane"] == n and r["arm"] == "a0"
                ]
                for n in a.j.MODES
            }
            base = j(f"controls/a07_quality/{s}/a0/completed.json")
        assert tr["identity"] == base["identity"]
        opts = {}
        for mode in a.x.OPTIONS:
            folder = root + "scores/" + mode + "/"
            opts[mode] = j(folder + "replay.json")
            nviews += len(opts[mode])
            a.k.paired(
                opts[mode],
                refs["clip"],
                c(folder + f"clip/stats/views_{tr['updates']}.csv"),
            )
            assert j(folder + "completed.json")["checkpoint"] == tr["checkpoint"]
        if is_ad:
            cfg = reg["variants"][arm]
            fork = ad.forks(s, i)[int(cfg["start"] == 19000)]
            parent = j(
                "controls/"
                + fork.relative_to(a.REPO / "results").as_posix()
                + "/trained.json"
            )
            assert (
                tr["parent"] == parent["checkpoint"]
                and tr["ema_parent"] == parent["ema"]
                and tr["config"] == cfg
            )
            assert tr["registration"] == j("freeze.json")["registration"]
            assert (
                tr["updates"] == cfg["end"]
                and tr["seconds"] == tr["blocks"][-1]["cumulative"] + tr["finish"]
            )
        src = pol["decision"]["source"]
        if arm == a.REFERENCE or is_ad:
            score = j(root + "scores/" + src + "/completed.json")["rows"]["clip"]
            resources[s, i, arm] = [
                score["render_fps_1080p"],
                base["rows"]["clip"]["render_fps_1080p"],
                base["rows"]["clip"]["gaussians"],
            ]
            for v, b in zip(opts[src], refs["clip"], strict=True):
                out = dict(scene=s, seed=i, arm=arm, **v)
                for k in a.j.TOL:
                    key = "png_" + k
                    out["a0_" + key] = float(b[key])
                    out["delta_" + key] = v[key] - float(b[key])
                paired.append(out)
        for rr in a.y.compare_scene(s, pol, tr["seconds"], base["seconds"], opts, refs):
            if rr["policy"] not in a.MODES:
                continue
            (prior,) = [
                q
                for q in allrecords
                if q["arm"] == arm
                and q["scene"] == s
                and q["seed"] == str(i)
                and q["policy"] == rr["policy"]
            ]
            rr.update(
                arm=arm,
                seed=i,
                quality_misses=" ".join(a.ab.quality_misses(rr)),
                max_tail_processes=int(prior["max_tail_processes"] or 0),
            )
            for key, value in rr.items():
                assert (
                    math.isclose(value, float(prior[key]), abs_tol=1e-12, rel_tol=0)
                    if isinstance(value, float)
                    else str(value) == prior[key]
                ), (key, value, prior[key])
            new.append(rr)
    print("replayed", len(new), nviews)
    if is_ad:
        from run_a05_mip360 import REPO

        def archive_digest(paths):
            return digest(
                b"".join(
                    z.read("controls/" + p.relative_to(REPO / "results").as_posix())
                    for p in paths
                )
            )

        assert (
            archive_digest(
                p / "trained.json" for s, i in sorted(ad.PAIRS) for p in ad.forks(s, i)
            )
            == ad.FORKS
        )
        assert archive_digest(ad.control_files()) == ad.CONTROLS
        assert (
            j("confirmation.json") == {"advance": [], "metrics": []}
            and not j("freeze.json")["arms"]
        )
        assert len(new) == 72 and len(allrecords) == 102
        assert ad.shortlist(new + historical, list(reg["variants"]), ad.SCREEN, 4) == (
            [],
            j("screen.json")["metrics"],
        )
        assert (
            not j("freeze.json")["winner"]
            and j("summary.json")["screen"] == j("screen.json")["metrics"]
        )
    else:
        historical = new
        assert len(new) == 324 and a.choose(new, j("freeze.json")["arms"]) == None

    for file in ("comparisons.csv", "summary.json", "registration.json", "freeze.json"):
        (D / (stage + "_" + file)).write_bytes(z.read(file))
    if is_ad:
        for n, h in ad.PINS.items():
            assert digest(z.read("controls/a07_4ac/" + n)) == h
        assert (
            sum(
                reg["variants"][r["arm"]]["end"] - reg["variants"][r["arm"]]["start"]
                for r in new
                if r["policy"] == "adaptive"
            )
            == j("summary.json")["new_updates"]
            == 80000
        )
        assert j("summary.json")["official"] is None
        save(
            "4ad_screen.csv",
            [
                r
                for r in allrecords
                if r["policy"] == "adaptive" and r["arm"] in reg["variants"]
            ],
        )
    else:
        c3 = [
            r
            for r in allrecords
            if r["policy"] == "adaptive" and r["arm"] == a.REFERENCE
        ]
        assert len(c3) == 15
        for r in c3:
            r["fps"], r["a0_fps"], r["a0_gaussians"] = resources[
                r["scene"], int(r["seed"]), r["arm"]
            ]
            for k in a.j.TOL:
                r["a0_png_" + k] = float(r["png_" + k]) - float(r["vs_clip_png_" + k])
        save("c3_pairs.csv", c3)
    z.close()
save("paired_views.csv", paired)
for group, path in [
    ("stage1", "a07_stage1_20261212/closeout"),
    ("stage2", "a07_stage2_bonsai"),
    ("stage3e", "a07_stage3e_bonsai"),
    ("profile", "a07_stage4_profile"),
    ("transfer", "a07_generalization_audit"),
]:
    for file in (Path("results") / path).glob("*.csv"):
        shutil.copyfile(file, D / (group + "_" + file.name))
fast = []
for r in c3:
    if r["seed"] != "42":
        continue
    s = r["scene"]
    folder = (
        Path("results/fastgs_all999_20261212_125809") / (s + "_fastgs") / "step_30000"
    )
    scores = json.loads((folder / "scores.json").read_text())
    assert scores["sources"]["snapshot_sha256"] == digest(
        (folder / "snapshot.json").read_bytes()
    )
    assert scores["evaluator_revision"] == a.j.png.GRAPHDECO_REVISION
    snap = json.loads((folder / "snapshot.json").read_text())
    for v, d in zip(snap["views"], scores["per_view"], strict=True):
        fast.append(
            dict(
                scene=s,
                view=v["name"],
                target=v["sha256"],
                psnr=d[0],
                ssim=d[1],
                lpips_vgg=d[2],
            )
        )
assert len(fast) == 246
save("fastgs_official.csv", fast)
archives = []
for stage in [*"jklmnopqrstuvwxyz", "aa", "ab", "ac", "ad"]:
    p = home / f"review_4{stage}.zip"
    if not p.exists():
        p = home / f"review_4{stage}/.zip"
    if not p.exists():
        continue
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        archives.append(
            dict(
                stage="4" + stage.upper(),
                sha256=digest(p.read_bytes()),
                entries=len(z.namelist()),
            )
        )
        for n in (
            "summary.json",
            "leaderboard.csv",
            "comparisons.csv",
            "scenes.csv",
            "aggregate.csv",
        ):
            if n in z.namelist() and stage not in ["ac", "ad"]:
                (D / ("4" + stage + "_" + n)).write_bytes(z.read(n))
save("archive_index.csv", archives)
print("paired views", len(paired), "archives", len(archives))

from PIL import Image

base = Path("results/a06_growth_repair_all9_uncapped")
shutil.copyfile(base / "graphdeco_per_view.csv", D / "a06_official.csv")
a06 = list(csv.DictReader((D / "a06_official.csv").open()))
assert len(a06) == 246 and {
    (r["scene"], r["view"], r["target_sha256"]) for r in a06
} == {(r["scene"], r["view"], r["target"]) for r in fast}
for s in ["room", "bonsai", "bicycle"]:
    targets = [r for r in fast if r["scene"] == s]
    idx = len(targets) // 2
    target = targets[idx]
    local = [r for r in a06 if r["scene"] == s]
    ai = next(i for i, v in enumerate(local) if v["view"] == target["view"])
    for arm, img in [
        (
            "fastgs",
            Path("results/fastgs_all999_20261212_125809")
            / (s + "_fastgs")
            / "step_30000"
            / f"{idx:04d}.png",
        ),
        ("a06", base / "runs" / (s + "_a06_s42") / "renders" / f"{ai:04d}.png"),
    ]:
        with Image.open(img) as image:
            assert (
                digest(
                    image.convert("RGB")
                    .crop((0, 0, image.width // 2, image.height))
                    .tobytes()
                )
                == target["target"]
            )
        shutil.copyfile(img, D / f"{s}_{arm}.png")

