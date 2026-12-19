"""Standalone LaTeX inputs, measured figures and deterministic image examples."""

from collections import defaultdict

from core import EXT, MESH, OUT, SCENES, VAR, directory, load, write


def fmt(x):
    if x is None:
        return "--"
    if isinstance(x, float):
        return f"{x:.6g}"
    return (
        str(x)
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def tex(name, items, fields):
    fields = fields.split()
    body = [
        r"\begingroup\scriptsize",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{" + "l" * len(fields) + "}",
        r"\hline",
        " & ".join(map(fmt, fields)) + r"\\ \hline",
    ]
    body += [" & ".join(fmt(r.get(k)) for k in fields) + r"\\" for r in items]
    if not items:
        body.append(r"\multicolumn{" + str(len(fields)) + r"}{l}{Unverified}\\")
    body += [r"\hline\end{tabular}}", r"\endgroup"]
    write(OUT / "tables" / (name + ".tex"), "\n".join(body) + "\n")


def tables(main, result, agg, pairs, mesh, robust, reg):
    settings = {
        "ch3_phases": [
            ("Formation", "0 to 11999"),
            ("Redistribution", "12000"),
            ("Standard features", "14000 to 14999"),
            ("Dual range and RMS", "15000 to 20999"),
            ("Cosine taper", "last 1800 updates"),
        ],
        "ch3_optimizer": [
            ("Adam", "FP32, betas 0.9 and 0.999"),
            ("Position", "0.00016 times scene scale, exponential decay"),
            ("Scale, quaternion, opacity", "0.005, 0.001, 0.05"),
            ("SH DC and remainder", "0.0025 and 0.000125"),
            ("Higher SH after 12K", "pair average, square-root two multiplier"),
            ("EMA", "8-update cadence, late half-life 64"),
        ],
        "ch3_density": [
            ("Edits", "600 through 11900 every 100"),
            ("Resets", "3000 and 6000"),
            ("Absolute gradient", "0.0008"),
            ("Donor cap", "0.4 percent"),
        ],
        "ch3_features": [
            ("VGG16 frozen conv indices", "0, 2, 5, 7"),
            ("Crop", "up to 384 square every other update"),
            ("Projection", "8 by 8 blocks then RMS normalization"),
            ("Gain", "9 divided by RGB elements"),
            ("SSIM, MSE, late RMS", "0.35, 1.125, 0.20"),
        ],
        "ch3_plane": [
            ("Training cutoff", "0.01 then fitted from index 9000"),
            ("Options", "fitted or 0.75 times fitted"),
            (
                "Selection",
                "positive MSE and structural gains after dropping respective best view",
            ),
        ],
        "ch4_protocol": [
            ("Official", "Every eighth starting at zero"),
            ("Development", "Every eighth remaining training image"),
            ("PNG", "RGB8 divided by 255 once"),
            ("LPIPS", "Graphdeco 0.1 VGG and Alex"),
        ],
        "ch4_controls": [
            ("Project control", "modified 30000 updates"),
            ("FastGS", "base scene-specific stock recipe"),
            ("Graphdeco", "default optimizer 30000 iterations"),
            ("DRGS", "21000 updates with calibrated EMA"),
        ],
        "ch4_registration": list(reg["workload"].items()),
        "ch4_hardware": [
            (k, str(v).splitlines()[0][:85])
            for k, v in load(OUT / "environment.json").items()
            if k in ("driver", "torch", "cuda", "triton", "pycolmap", "python")
        ],
        "ch7_settings": [
            ("Cameras", "up to 64 evenly spaced fitting views"),
            ("Reduction", "4 per dimension"),
            ("Alpha", "above 0.7"),
            ("Grid", "cap 192, truncation 4 voxels"),
            ("TSDF", "depth limit 8 times scene scale"),
        ],
    }
    for n, vals in settings.items():
        tex(n, [{"item": k, "value": v} for k, v in vals], "item value")
    tex(
        "ch4_scenes",
        [
            dict(
                scene=s,
                **{k: len(v) for k, v in load(OUT / "inputs" / s / "dev.json").items()},
            )
            for s in SCENES
            if (OUT / "inputs" / s / "dev.json").exists()
        ],
        "scene train development test",
    )
    off = [r for r in main if r["protocol"] == "official"]
    tex(
        "ch5_external",
        [v for v in agg if v["protocol"] == "official"],
        "method scenes views psnr ssim lpips_vgg lpips_alex seconds",
    )
    tex(
        "ch5_development",
        [r for r in robust if r["seed"] == 42],
        "scene psnr ssim lpips_vgg speedup quality_pass",
    )
    for name, fields in {
        "quality": "psnr ssim lpips_vgg",
        "perception": "lpips_vgg lpips_alex",
        "efficiency": "training_s deployment_s seconds wall_s isolated",
        "memory": "peak_bytes reserved_bytes",
        "population": "gaussians",
        "storage": "model_bytes",
        "rendering": "fps render_s views",
    }.items():
        tex("ch5_" + name, off, "scene method " + fields)
    for name, keys in {
        "ch5_equal": ["equal_live", "equal_deployed", "common_time"],
        "ch6_components": VAR,
        "ch6_dual": ["standard"],
        "ch6_rms": ["no_rms"],
        "ch6_projection": ["no_projection"],
        "ch6_optimizer": ["single_sh", "fused"],
        "ch6_plane": ["near"],
    }.items():
        tex(
            name,
            [r for r in pairs if r["contrast"] in keys],
            "protocol scene seed contrast psnr ssim lpips_vgg lpips_alex seconds speedup",
        )
    tex("ch6_robustness", robust, "scene seed psnr ssim lpips_vgg speedup quality_pass")
    tex(
        "ch6_negative",
        [r for r in robust if not r["quality_pass"]],
        "scene seed misses",
    )
    for name, keys in {
        "raw": "raw_vertices raw_triangles raw_components raw_boundary raw_nonmanifold",
        "clean": "clean_vertices clean_triangles clean_components clean_boundary clean_nonmanifold",
        "time": "extraction_s cleanup_s voxel grid",
        "consistency": "valid raw_hit clean_hit cross_view_median clean_self_median",
        "edit": "edit_passed edit_selection edit_modified edit_outside edit_max_error",
    }.items():
        tex("ch7_" + name, mesh, "scene method condition " + keys)


def figures(main, result, pairs, views, meshes, comparisons):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw, ImageOps

    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.grid": True,
            "grid.alpha": 0.18,
        }
    )
    colors = {
        "DRGS": "#006c70",
        "control": "#805192",
        "Graphdeco": "#b37c15",
        "FastGS": "#385ca2",
    }

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / (name + ".pdf"), bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 2.3))
    for i, (a, b, title) in enumerate(
        [
            (0, 12000, "Formation"),
            (9000, 21000, "Fitted near plane"),
            (12000, 21000, "Paired SH"),
            (14000, 21000, "Feature guidance"),
            (15000, 21000, "Dual range + RMS"),
            (19200, 21000, "Taper"),
        ]
    ):
        ax.barh(title, b - a, left=a, color=["#006c70", "#385ca2", "#b37c15"][i % 3])
    ax.set_xlabel("Optimization index")
    save(fig, "01_schedule")
    live = [
        v
        for v in result
        if v["protocol"] == "dev"
        and v["seed"] == 42
        and v["condition"] in ("live", "native")
        and v["method"] in ("DRGS", "control")
    ]
    for name, x, y in [
        ("02_psnr", "updates", "psnr"),
        ("03_ssim", "updates", "ssim"),
        ("04_vgg", "updates", "lpips_vgg"),
        ("04_alex", "updates", "lpips_alex"),
        ("05_clock", "seconds", "psnr"),
        ("05_population", "updates", "gaussians"),
    ]:
        if not live:
            continue
        fig, axes = plt.subplots(3, 3, figsize=(10, 7))
        for ax, s in zip(axes.flat, SCENES):
            for m in ("DRGS", "control"):
                g = [r for r in live if r["scene"] == s and r["method"] == m]
                ax.plot(
                    [v[x] for v in g], [v[y] for v in g], ".-", color=colors[m], label=m
                )
            ax.set_title(s)
        axes.flat[0].legend(fontsize=7)
        fig.supxlabel(x + " | lines join measured milestones only")
        fig.supylabel(y)
        save(fig, name)
    off = [r for r in main if r["protocol"] == "official"]
    if off:
        for name, x, y in [
            ("06_training", "scene", "seconds"),
            ("07_quality_time", "seconds", "psnr"),
            ("08_quality_count", "gaussians", "psnr"),
            ("09_peak", "scene", "peak_bytes"),
            ("09_storage", "scene", "model_bytes"),
            ("10_fps", "scene", "fps"),
            ("19_backbones", "lpips_vgg", "lpips_alex"),
        ]:
            fig, ax = plt.subplots(figsize=(8, 3.7))
            for m, col in colors.items():
                g = [r for r in off if r["method"] == m and r.get(y) != None]
                if g:
                    ax.scatter(
                        [v[x] for v in g], [v[y] for v in g], label=m, color=col, s=26
                    )
            ax.set(xlabel=x, ylabel=y)
            if ax.has_data():
                ax.legend(fontsize=8)
            save(fig, name)
    for name, keep, y in [
        (
            "11_scene",
            lambda r: r["protocol"] == "official" and r["contrast"] in EXT,
            "psnr",
        ),
        ("17_components", lambda r: r["contrast"] in VAR, "psnr"),
        ("18_range", lambda r: r["contrast"] == "standard", "lpips_vgg"),
        ("20_seeds", lambda r: r["contrast"] == "robustness", "ssim"),
        ("21_conflict", lambda r: r["contrast"] in VAR, "conflict"),
        (
            "22_optimizer",
            lambda r: r["contrast"] in ("fused", "single_sh"),
            "optimizer_ms",
        ),
        ("22_pipeline", lambda r: r["contrast"] in ("fused", "single_sh"), "seconds"),
    ]:
        g = [r for r in pairs if keep(r) and r.get(y) != None]
        if not g:
            continue
        fig, ax = plt.subplots(figsize=(7, max(2, len(g) * 0.22)))
        ax.axvline(0, color=".4", lw=0.8)
        ax.scatter(
            [r[y] for r in g],
            [f"{r['scene']} {r['seed']} / {r['contrast']}" for r in g],
            color=colors["DRGS"],
        )
        ax.set_xlabel("DRGS minus comparison | " + y)
        save(fig, name)

    def gallery(name, items, center=None):
        if not items:
            return
        result = Image.new("RGB", (420 * len(items), 312), "white")
        for i, (label, img) in enumerate(items):
            if center and min(img.size) >= 8:
                x, y = center
                w, h = img.size
                img = img.crop(
                    (
                        int((x - 0.12) * w),
                        int((y - 0.12) * h),
                        int((x + 0.12) * w),
                        int((y + 0.12) * h),
                    )
                )
            result.paste(ImageOps.contain(img, (418, 278)), (420 * i, 30))
            ImageDraw.Draw(result).text(
                (420 * i + 5, 5), label, fill="#123d52", font_size=16
            )
        result.save(folder / (name + ".png"))

    byview = defaultdict(dict)
    for v in views:
        if v["primary"] and v["protocol"] == "official":
            byview[v["scene"], v["view"]][v["method"]] = v

    def compare(name, key):
        items = []
        for m in ("Graphdeco", "FastGS", "control", "DRGS"):
            if m not in byview[key]:
                continue
            im = Image.open(OUT / byview[key][m]["path"])
            w, h = im.width // 2, im.height
            if not items:
                items.append(("Reference", im.crop((0, 0, w, h))))
            items.append((m, im.crop((w, 0, 2 * w, h))))
        gallery(name, items)
        gallery(name + "_crop", items, (0.5, 0.5))

    for s in SCENES:
        candidates = [k for k in byview if k[0] == s]
        if not candidates:
            continue
        compare("12_13_" + s, candidates[0])
        compare("14_15_" + s, candidates[len(candidates) // 2])
        losses = [
            v
            for v in comparisons
            if v["scene"] == s
            and v["other"] == "FastGS"
            and v["protocol"] == "official"
        ]
        if losses:
            compare(
                "16_min_psnr_delta_" + s,
                (s, min(losses, key=lambda v: v["psnr"])["view"]),
            )
            conflict = [v for v in losses if v["lpips_vgg"] * v["lpips_alex"] < 0]
            if conflict:
                compare("19_first_disagreement_" + s, (s, conflict[0]["view"]))
    if meshes:
        fig, ax = plt.subplots(figsize=(8, 4))
        for m, col in colors.items():
            g = [r for r in meshes if r["method"] == m and r["condition"] == "matched"]
            if g:
                ax.scatter(
                    [r["scene"] for r in g],
                    [r["clean_boundary"] for r in g],
                    label=m,
                    color=col,
                )
        ax.set_ylabel("Boundary edges after cleanup")
        ax.legend()
        save(fig, "26_topology")
    for s in MESH:
        for c in ("matched", "deployed"):
            g = [r for r in meshes if r["scene"] == s and r["condition"] == c]
            raw = []
            for r in g:
                src = directory(r["task"]) / "mesh" / r["folder"]
                prefix = s + "_" + c + "_" + r["method"]
                raw.append((r["method"], Image.open(src / "raw.png")))
                for name, files in [
                    (
                        "23_25",
                        ["reference", "prediction", "depth", "raw", "clean", "wire"],
                    ),
                    ("28_29", ["before", "create", "reopen"]),
                ]:
                    items = [
                        (k, Image.open(src / (k + ".png")))
                        for k in files
                        if (src / (k + ".png")).exists()
                    ]
                    gallery(name + "_" + prefix, items)
                    for i, xy in enumerate(
                        {
                            "room": [(0.38, 0.765), (0.25, 0.56), (0.46, 0.85)],
                            "kitchen": [(0.57, 0.39), (0.77, 0.56)],
                            "bonsai": [(0.60, 0.49), (0.49, 0.22)],
                        }[s]
                    ):
                        gallery("27_30_" + name + "_" + prefix + str(i), items, xy)
            gallery("24_" + s + "_" + c, raw)
