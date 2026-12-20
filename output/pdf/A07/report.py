"""Build from the bundled CSVs. Optional first argument is review_closeout.zip."""

from pathlib import Path
import csv, io, json, hashlib, math, sys, zipfile
from statistics import mean
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit

ROOT = Path(__file__).resolve().parent
D = ROOT / "data"


def rows(name):
    with (D / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def js(name):
    return json.loads((D / (name + ".json")).read_text())


def avg(g, k):
    return mean(float(x[k]) for x in g)


def fmt(r, k, n=3):
    return f"{float(r[k]):.{n}f}"


def delta(r, k, n=3):
    return f"{float(r[k]):+.{n}f}"


def save(name, data):
    with (D / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


pairs = rows("c3_pairs")
nine = [x for x in pairs if x["seed"] == "42"]
repeat = [x for x in pairs if x["seed"] != "42"]
screen = rows("4ad_screen")
ac = js("4ac_summary")
prior = rows("stage1_fastgs_vs_archived_a06")
keys = ["psnr", "ssim", "lpips_vgg"]


def official(path):
    with zipfile.ZipFile(path) as z:
        if z.testzip() or len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Corrupt review")

        def read(n):
            return json.loads(z.read(n))

        def table(n):
            return list(csv.DictReader(io.StringIO(z.read(n).decode())))

        def digest(n):
            return hashlib.sha256(z.read(n)).hexdigest()

        reg = read("registration.json")
        freeze = read("freeze.json")
        result = read("summary.json")
        if (
            reg["recipe"] != "C3_dual_rms"
            or reg["updates"] != 21000
            or reg["seed"] != 42
            or reg["scorer"] != "54c035f7834b564019656c3e3fcc3646292f727d"
            or result["development_pass"] is not False
            or freeze["registration"] != digest("registration.json")
            or freeze["comparisons"] != digest("comparisons.csv")
            or freeze["comparisons"] != js("4ad_freeze")["comparisons"]
            or freeze["arms"] != ["C3_dual_rms"]
        ):
            raise ValueError("Wrong closeout")
        f = rows("fastgs_official")
        views = table("views.csv")
        ref = {(r["scene"], r["view"], r["target"]): r for r in f}
        actual = {(r["scene"], r["view"], r["target"]) for r in views}
        if set(ref) != actual or len(views) != len(ref) or len(views) != 246:
            raise ValueError("Official target mismatch")
        a06 = {
            (r["scene"], r["view"], r["target_sha256"]): r for r in rows("a06_official")
        }
        if set(a06) != actual:
            raise ValueError("Archived targets do not match")
        for r in views:
            a = a06[r["scene"], r["view"], r["target"]]
            for k in keys:
                r["vs_a06_" + k] = float(r["png_" + k]) - float(a[k])
            b = ref[r["scene"], r["view"], r["target"]]
            for k in keys:
                r["vs_fastgs_" + k] = float(r["png_" + k]) - float(b[k])
        scenes = table("official/scenes.csv")
        if sorted(r["scene"] for r in scenes) != sorted(r["scene"] for r in nine):
            raise ValueError("Scene mismatch")
        for r in scenes:
            s = r["scene"]
            v = [t for t in views if t["scene"] == s]
            folder = "official/" + s + "/"
            if [x["view"] for x in v] != read(folder + "split.json")["test"]:
                raise ValueError("Wrong order")
            if len(read(folder + "score/replay.json")) != len(v):
                raise ValueError("Missing view")
            for i, raw in enumerate(read(folder + "score/replay.json")):
                if any(str(value) != v[i][k] for k, value in raw.items()):
                    raise ValueError("Inconsistent view scores")
            for k in keys:
                if not math.isclose(
                    avg(v, "png_" + k), float(r["png_" + k]), abs_tol=1e-9
                ):
                    raise ValueError("Wrong mean")
                r["vs_fastgs_" + k] = avg(v, "vs_fastgs_" + k)
                r["vs_a06_" + k] = avg(v, "vs_a06_" + k)
        for k in keys:
            if not math.isclose(
                avg(scenes, "png_" + k),
                result["official"]["mean"]["png_" + k],
                abs_tol=1e-9,
            ):
                raise ValueError("Wrong result")
        save("official_pairs", views)
        save("official_scenes", scenes)
        return scenes


end = official(sys.argv[1]) if len(sys.argv) > 1 else None
suffix = "_with_test" if end else ""
for label, file in [("R", "segoeui"), ("B", "segoeuib")]:
    path = Path("C:/Windows/Fonts") / (file + ".ttf")
    if path.exists():
        pdfmetrics.registerFont(TTFont(label, str(path)))
    else:
        pdfmetrics.registerFont(
            TTFont(label, "VeraBd.ttf" if label == "B" else "Vera.ttf")
        )
W, H = 595, 842
pdf = Canvas(str(ROOT / ("A07_report" + suffix + ".pdf")), pagesize=(W, H))
pdf.setTitle("A07 | Quality and training cost in 3D Gaussian Splatting")
navy = "#112D43"
ink = "#1D3546"
green = "#007569"
red = "#B0412F"
grey = "#486477"
pale = "#E6F5F0"
line = "#DBE5EA"
md = []
num = 0
y = 0


def text(x, t, s, size=10, font="R", col=ink, right=False):
    pdf.setFont(font, size)
    pdf.setFillColor(HexColor(col))
    (pdf.drawRightString if right else pdf.drawString)(x, H - t, str(s))


def rect(x, t, w, h, col):
    pdf.setFillColor(HexColor(col))
    pdf.rect(x, H - t - h, w, h, stroke=0, fill=1)


def page(label, title, lead):
    global y, num
    if num:
        print("page", num, "bottom", y)
        if y > 793:
            raise ValueError("Page overflow")
        pdf.showPage()
    num += 1
    rect(0, 0, W, 6, green)
    text(40, 37, "A07   /   RESEARCH REPORT", 9, "B", green)
    text(555, 37, label.upper(), 9, "B", grey, True)
    text(40, 82, title, 23, "B", navy)
    if pdfmetrics.stringWidth(title, "B", 23) > 515:
        raise ValueError(title)
    rect(40, 800, 515, 1, line)
    text(
        40,
        818,
        "3D GAUSSIAN SPLATTING    /    MIP-NERF 360                                       " + ("18" if end else "17") + " DEC 2026",
        8,
        "B",
        grey,
    )
    text(555, 818, f"{num:02}", 9, "B", green, True)
    y = 109
    md.append("# " + title)
    p(lead, 12, 17, grey)


def p(s, size=10.5, lh=15, color=ink):
    global y
    md.append(s)
    for l in simpleSplit(s, "R", size, 514):
        text(40, y, l, size, "R", color)
        y += lh
    y += 9


def h(s):
    global y
    y += 10
    text(40, y, s, 13, "B", navy)
    y += 22
    md.append("## " + s)


def note(s, warn=False):
    global y
    ls = simpleSplit(s, "B", 10.4, 479)
    rect(40, y - 11, 515, 15 * len(ls) + 19, "#FFF0EA" if warn else pale)
    rect(40, y - 11, 3, 15 * len(ls) + 19, red if warn else green)
    for l in ls:
        text(54, y + 6, l, 10.4, "B", red if warn else green)
        y += 15
    y += 25
    md.append("> " + s)


def table(header, data, widths, fs=9.4, rh=21, bold=()):
    global y
    assert sum(widths) == 515
    md.append(
        "\n".join(
            "| " + " | ".join(map(str, r)) + " |"
            for r in [header, ["---"] * len(header), *data]
        )
    )
    for i, row in enumerate([header, *data]):
        bg = (
            navy
            if not i
            else pale
            if i in bold
            else ("#F0F5F7" if i % 2 else "#FAFBFC")
        )
        rect(40, y - 11, 515, rh - 0.4, bg)
        x = 40
        for k, (v, w) in enumerate(zip(row, widths, strict=True)):
            font = "B" if i == 0 or i in bold else "R"
            sz = min(fs, (w - 10) / max(0.1, pdfmetrics.stringWidth(str(v), font, 1)))
            if sz < 7.2:
                print("small", v, sz)
            text(
                x + w - 6 if k else x + 6,
                y - 11 + rh / 2 + sz * 0.34,
                v,
                sz,
                font,
                "#FFFFFF" if not i else green if i in bold else ink,
                bool(k),
            )
            x += w
        y += rh
    y += 9


def gains(r):
    return [delta(r, "vs_clip_png_" + k, n) for k, n in zip(keys, [3, 6, 5])]


def scores(r):
    return [fmt(r, "png_" + k, n) for k, n in zip(keys, [3, 6, 5])]


page(
    "01    /    Findings",
    "A07   |   Faster 3D Gaussian Splatting",
    "Can a shorter training schedule improve detail and preserve image quality? A study of structural changes, perceptual supervision and training cost across nine Mip-NeRF 360 scenes.",
)
for i, (v, l) in enumerate(
    [
        ("1.89x", "A0 time / C3 time"),
        ("+0.207 dB", "Mean PSNR gain"),
        ("14 of 15", "Quality wins"),
    ]
):
    x = 40 + i * 174
    rect(x, y - 9, 167, 70, pale)
    text(x + 10, y + 20, v, 19, "B", green)
    text(x + 10, y + 43, l, 9.5, "B", navy)
y += 85
h("Abstract")
p(
    "A07 began as a test of whether regional recovery after densification could guide training. The most reliable gains came from a simpler recipe. We limited late structural edits, refined full images and added intermittent perceptual gradients. We tested the same 21,000-update recipe, C3, against the 30,000-update A06 control, A0, with matched scene, seed and GPU assignments."
)
p(
    "On the nine seed-42 development scenes, C3 reduced mean training time by 47.1% and improved all three quality measures in every scene. Five of six additional scene-seed pairs also passed. The only miss was structural similarity on Bicycle at seed 44. Twelve further treatments failed to fix it."
)
h("Primary comparison on development cameras")
table(
    ["Method", "PSNR (dB)", "SSIM", "LPIPS", "Time (s)", "Gaussians"],
    [
        ["A0, clipped", "26.1312", "0.801101", "0.22619", "571.87", "1.135 M"],
        ["C3, 21K", "26.3386", "0.803493", "0.22218", "302.46", "1.047 M"],
        ["Change", "+0.2074", "+0.002392", "-0.00401", "-269.41", "-87,441"],
    ],
    [104, 85, 80, 73, 75, 98],
    bold=(2,),
)
p(
    "Values are equal-scene means. Higher PSNR and SSIM and lower VGG LPIPS indicate better quality. The image scores use the Graphdeco PNG evaluator. Time includes inherited training and fitting-only calibration. The speed factor is the ratio of mean times. Timers exclude evaluation, checkpoint I/O and restaging the calibration cache.",
    10,
    14,
)
note(
    "4AD failed its selection rule. No candidate qualified for automatic official evaluation. The 1.89x result compares C3 with A0 on development cameras. It cannot establish a speed advantage over FastGS.",
    True,
)
h("Official test outcome" if end else "Recommendation")
p(
    ("The fixed C3 recipe averaged 27.593 dB, 0.81694 SSIM and 0.22119 LPIPS across nine scenes. " if end else "Close the search and retain C3 as the primary research result. ")
    + (
        "It exceeded base FastGS on all three means and trailed FastGS-Big on all three. Against local FastGS, C3 improved SSIM and LPIPS in every scene, using 2.79 times as many Gaussians on average. Page 12 gives the full comparison."
        if end
        else "One fixed official benchmark could supply the missing comparison with FastGS."
    )
)
page(
    "02    /    Study design",
    "Which comparisons are valid?",
    "A07 uses two camera splits and two types of baseline. The distinction determines which performance claims the data support.",
)
h("Historical starting point on official views")
table(
    ["Source", "PSNR (dB)", "SSIM", "LPIPS", "Time (min)", "Count"],
    [
        ["A06 archive", "27.4010", "0.81596", "0.22485", "32.57", "1.150 M"],
        ["FastGS local", "27.4749", "0.79743", "0.26126", "12.33", "0.381 M"],
        ["FastGS paper", "27.56", "0.797", "0.261", "1.93", "0.400 M"],
        ["FastGS-Big paper", "27.93", "0.820", "0.216", "3.58", "1.150 M"],
    ],
    [127, 84, 74, 73, 85, 72],
)
p(
    "The first two rows cover nine scenes on a GTX 1660 SUPER with the same 246 targets. The archive and the synchronized FastGS run use different clocks. The published rows come from Table 1 of FastGS on an RTX 4090. Timing across those environments is descriptive only. The local FastGS-Big run reached a scored endpoint on Bonsai alone."
)
p(
    "A06 gained 0.01853 SSIM and reduced LPIPS by 0.03642 relative to local FastGS, while trailing by 0.074 dB. This motivated a quality-first objective with a soft 2x training-speed target against A0."
)
h("Camera separation and scoring")
p(
    "In ordered camera lists, every eighth image starting at index zero belongs to the official test. The development protocol reserves every eighth remaining camera for validation. The other cameras supply all fitting gradients, recovery signals and near-plane calibration. Development results informed the search."
)
p(
    "The main comparison averages views within each scene, then gives each of the nine scenes equal weight. It uses 216 development views at seed 42. Bicycle and Garden at seeds 43, 44 and 45 form a separate repeat set of 129 view observations. These repeats cover only two scenes."
)
h("Decision rule")
p(
    "For each scene and seed, require strictly better PSNR, SSIM and VGG LPIPS against each of three A0 readings. These are the native trainer, the trainer with a fitted near plane and the clipped PNG evaluation. Count a win only when all nine comparisons pass. Report 2x separately for 4AC and 4AD."
)
note(
    "The trainer and PNG pipelines have different score scales. The tables use PNG scores unless marked otherwise. The two SSIM failures on Bicycle measure the same views and are correlated."
)
page(
    "03    /    Method",
    "How the method changed",
    "The project tested whether reducing structural disruption and spending computation on useful detail could shorten training without sacrificing generalization.",
)
h("1   |   Test late edits from the same state")
p(
    "A Bonsai experiment forked a shared checkpoint just before 15K. Four arms used the same camera order and switched late opacity resets and growth independently. The table shows native scores at 30K on 32 development views."
)
table(
    ["Arm", "Resets", "Growth", "PSNR", "SSIM", "LPIPS", "Gaussians"],
    [
        [
            r["arm"].upper(),
            *m,
            fmt(r, "psnr", 4),
            fmt(r, "ssim", 5),
            fmt(r, "lpips_vgg", 5),
            f"{int(r['gaussians']):,}",
        ]
        for r, m in zip(
            [r for r in rows("stage2_comparisons") if r["updates"] == "30000"],
            [("On", "On"), ("Off", "On"), ("On", "Off"), ("Off", "Off")],
            strict=True,
        )
    ],
    [50, 62, 70, 82, 77, 79, 95],
    bold=(4,),
)
p(
    "With late resets disabled, disabling growth improved PSNR by 0.046 dB. With resets active it cost 0.351 dB. In 110 of 128 reset-affected patch observations, both RGB and gradient error had yet to recover together by the last sample at 90 updates. These results justified testing a quieter final phase."
)
h("2   |   Compare selective work with fixed sampling")
p(
    "The regional controller tracked error, learning progress and cost to choose growth, optimization or rest. The 3E Bonsai pilot compared balanced coverage with a fixed schedule. The balanced suffix saved 15.55 seconds, but lost 0.0077 dB and added 0.000118 LPIPS. Early eight-scene transfer produced zero strict joint wins."
)
h("3   |   Measure where computation goes")
p(
    "In the early Bonsai component profile at 15K, native absolute-gradient backward took 23.34 ms and an Adam copy took 9.38 ms. Attribution on a scored view took 57.71 ms. Scatter reduction lowered that part to 25.30 ms. Those are selected operations on one machine, so extrapolating them to a campaign would be misleading."
)
note(
    "The experiments shifted toward fewer edits, cached views and a stable full-frame refinement phase. Adaptive regional routing remained a hypothesis to test against simpler controls."
)

page(
    "04    /    Reproducibility",
    "The C3 training recipe",
    "One schedule applies to all scenes. At 21K, C3 uses the averaged parameters and a near plane chosen from fitting images. The new structural corrections in 4AD are excluded.",
)
h("Timeline   /   optimizer updates")
for x, w, label, col in [
    (40, 280, "0 to 12K    Formation", navy),
    (322, 81, "12 to 15K", "#27617A"),
    (405, 150, "15 to 21K    Refinement", green),
]:
    rect(x, y - 9, w, 30, col)
    text(x + 8, y + 10, label, 9, "B", "#FFFFFF")
y += 48
p(
    "Formation. Cache fitting pixels, render full images and retain early absolute-gradient growth. Reset opacity at 3K and 6K. Switch to the fitted near plane at 9K and omit the 9K reset. The last scheduled population edit occurs at 11.9K."
)
p(
    "Transition. At 12K, reassign up to 0.4% of rows through long-axis splitting paired with removal of weak donors. This keeps the population fixed. Begin feature supervision at 14K. From 15K onward, use the dual-range feature schedule and an RMS term."
)
h("Refinement loss and gradient")
note("L = 0.65 L1 + 0.35 L_SSIM + 1.125 MSE + 0.20 sqrt(MSE + (4/255)^2)")
p(
    "The expression is the image loss in the last 6K updates. Every second update adds a VGG feature gradient from a patch. Feature calls alternate the original image range and an affine compression of clipped RGB into [0.5, 1]. The algorithm projects away the part opposing the RGB residual within each 8 by 8 block and scales the result to unit RMS. It adds this direction with gain 9 divided by the image element count."
)
p(
    "The 21K recipe makes 3,500 feature calls in total. After 12K it averages pairs of higher-order spherical harmonic gradients before updating those parameters. Other groups update every step. The method uses a 64-step half-life for exponential averaging in refinement and tapers learning rates during the final 1,800 updates."
)
h("Fitting-only decision at deployment")
p(
    "Compare the fitted near plane with 75% of its depth. For each of MSE and structural error, drop the most favorable camera gain and average the rest in dB. Use the shorter cutoff only if both remaining gains are positive. Room alone switched at seed 42, gaining 0.1854 PNG dB over the default C3 cutoff."
)
p(
    "Implementation sources include quality_4o_engine.py, quality_4p_engine.py, quality_4r_engine.py, quality_4aa_engine.py, quality_4ab_engine.py and run_quality_4x.py.",
    9,
    13,
    grey,
)
page(
    "05    /    Main results",
    "Where C3 improved reconstruction",
    "All nine seed-42 scenes passed the quality tests. Treehill alone reached the advisory 2x speed target. Gains below are relative to clipped A0 on the same development views.",
)
h("Figure 1    |    PSNR gain in dB")
for x0, label, col in [(354, "Indoor", green), (446, "Outdoor", "#366788")]:
    rect(x0, y - 31, 9, 9, col)
    text(x0 + 14, y - 23, label, 9, "R", grey)
indoor = ["room", "bonsai", "counter", "kitchen"]
for r in sorted(nine, key=lambda x: -float(x["vs_clip_png_psnr"])):
    d = float(r["vs_clip_png_psnr"])
    text(40, y + 1, r["scene"].title(), 9.7)
    rect(115, y - 8, 370, 10, "#EAF0F3")
    rect(115, y - 8, 740 * d, 10, green if r["scene"] in indoor else "#366788")
    text(546, y + 1, f"+{d:.3f}", 9.6, "B", navy, True)
    y += 18
y += 7
p(
    "Indoor scenes gained 0.302 dB on average. Outdoor scenes gained 0.132 dB. Room and Bonsai accounted for the largest improvements. Flowers had the narrowest LPIPS gain.",
    10.4,
    15,
)
table(
    ["Scene", "Views", "PSNR", "SSIM", "LPIPS", "Gain dB", "Time (s)", "Speed"],
    [
        [
            r["scene"].title(),
            r["views"],
            *scores(r),
            gains(r)[0],
            fmt(r, "seconds", 1),
            fmt(r, "speedup", 2) + "x",
        ]
        for r in nine
    ]
    + [["Mean", "216*", "26.339", "0.803493", "0.22218", "+0.207", "302.5", "1.89x"]],
    [78, 46, 63, 73, 66, 62, 68, 59],
    fs=9.3,
    rh=20,
    bold=(10,),
)
p(
    "* View count is a total. All 216 leave-one-view-out checks retained a quality win for the corresponding scene. Views share geometry and training data, so this sensitivity test does not measure independent replication.",
    9.6,
    13.5,
    grey,
)
note(
    "C3 averaged 308.6 FPS in the local 1080p render test versus 296.8 for A0. Mean reported C3 peak allocation was 2.93 GiB. The highest was 4.54 GiB. These figures apply to the measured development runs."
)
page(
    "06    /    Ablations",
    "What earned its computation?",
    "Abbreviated screens used different subsets. The tables below keep coverage fixed within each comparison. Time includes the full inherited training path.",
)
h("4AC   /   matched loss changes over four scenes")
names = [
    "Standard features",
    "Dual range",
    "Standard + RMS",
    "Dual + RMS (C3)",
    "No late features",
    "Half feature rate",
]
table(
    ["Treatment", "PSNR (dB)", "SSIM", "LPIPS", "Time (s)"],
    [
        [n, *scores(r), fmt(r, "seconds", 2)]
        for n, r in zip(names, ac["mechanism"], strict=True)
    ],
    [173, 88, 87, 83, 84],
    bold=(4,),
)
p(
    "On Bicycle, Bonsai, Garden and Flowers, adding RMS to dual-range features gained 0.05465 dB and cost 0.000199 SSIM. Removing the late features saved 11.92 seconds but worsened LPIPS by 0.00324 versus C3. Dual range alone changed PSNR very little relative to standard features."
)
h("4AC   /   full coverage at seed 42")
table(
    ["Treatment", "PSNR (dB)", "SSIM", "LPIPS", "Time (s)"],
    [
        [n, *scores(r), fmt(r, "seconds", 2)]
        for n, r in zip(
            ["C3, 21K", "Gated growth", "SH every four steps", "C3, 23K"],
            ac["nine"],
            strict=True,
        )
    ],
    [173, 88, 87, 83, 84],
    bold=(1,),
)
p(
    "All four methods passed 9/9 and then 5/6 repeats. Extending C3 to 23K reduced LPIPS by 0.00087 at a cost of 30.0 seconds per scene. Gated growth lost 0.0213 dB. Less frequent color updates saved 1.2%. Concurrent processes were sampled in some alternatives, limiting small timing claims."
)
h("Does adaptive allocation explain the gains?")
p(
    "On the two-scene screen, all nine routing variants had higher mean LPIPS than the sparse fixed control. None achieved the predefined advance. The 4AC routing signal compared recent error reduction for treated and untreated patches. Because patches share Gaussians, it cannot isolate a local causal benefit."
)
note(
    "The data support the complete C3 recipe against A0. They do not establish that recovery-based allocation is the source of the improvement or a novel contribution."
)
page(
    "07    /    Replication",
    "One repeat changes the conclusion",
    "The additional seeds reuse the same two scenes. The table reports C3 minus clipped A0. Positive PSNR and SSIM and negative LPIPS favor C3.",
)
table(
    ["Scene", "Seed", "Gain dB", "SSIM change", "LPIPS change", "Speed", "Quality"],
    [
        [
            r["scene"].title(),
            r["seed"],
            *gains(r),
            fmt(r, "speedup", 2) + "x",
            "Pass" if r["quality_pass"] == "True" else "Miss",
        ]
        for r in repeat
    ],
    [80, 47, 66, 91, 94, 68, 69],
)
p(
    "The repeat averages improved by 0.105 dB, 0.000849 SSIM and 0.00495 lower LPIPS. Bicycle 44 lost 0.000334 trainer SSIM and 0.000312 PNG SSIM against clipped A0. It improved all three native comparisons. Dropping any one of its 22 views still left C3 short."
)
h("Figure 2    |    Bicycle 44, per-view PNG SSIM change")
v = [
    r
    for r in rows("paired_views")
    if r["seed"] == "44" and r["arm"] == "C3_dual_rms" and r["scene"] == "bicycle"
]
v.sort(key=lambda r: float(r["delta_png_ssim"]))
hmax = max(abs(float(r["delta_png_ssim"])) for r in v)
z = y + 57
rect(40, z, 515, 1, grey)
for i, r in enumerate(v):
    d = float(r["delta_png_ssim"])
    vheight = d * 61 / hmax
    rect(44 + 23.2 * i, min(z, z - vheight), 17, abs(vheight), green if d > 0 else red)
text(40, z - 59, "14 lower", 9, "B", red)
text(555, z + 58, "8 higher", 9, "B", green, True)
y += 146
p(
    f"Views are ordered by change, from {float(v[0]['delta_png_ssim']):+.6f} to {float(v[-1]['delta_png_ssim']):+.6f}. The largest declines occurred on _DSC8734.JPG, _DSC8873.JPG and _DSC8745.JPG. The same three views led the losses for the closest 4AD treatment.",
    10,
    14,
    grey,
)
h("A useful counterexample")
p(
    "The earlier Gain9 run passed Bicycle 44 by 0.000078 PNG SSIM. Its PSNR gain was 0.0406 dB and its LPIPS reduction was 0.00241. C3 improved both margins further and lost SSIM. The comparison involves several schedule and objective changes, so the data cannot identify a single cause."
)
note(
    "Selecting Gain9 for just this case after inspecting the results would leak development information into the reported rule. Keep C3 fixed and report the exception."
)

page(
    "08    /    Final screen",
    "4AD   |   No treatment passed",
    "Twelve methods each ran on Bicycle 44 and Flowers 42. They used 80,000 new updates across 24 continuations. No method advanced to confirmation. There were zero official updates.",
)
h("Change from clipped A0 on the two screening pairs")
data = []
for n in js("4ad_registration")["variants"]:
    b, f = sorted([r for r in screen if r["arm"] == n], key=lambda r: r["scene"])
    data.append(
        [
            n.replace("_", " "),
            *gains(b),
            gains(f)[1],
            "Pass" if f["quality_pass"] == "True" else "Miss",
        ]
    )
table(
    ["Treatment", "Bike dB", "Bike SSIM", "Bike LPIPS", "Flowers SSIM", "Flowers"],
    data,
    [119, 65, 87, 83, 98, 63],
    fs=9.2,
    rh=20,
    bold=(1,),
)
p(
    "All score columns are signed PNG changes. The last column uses the full nine quality checks. Every Bicycle result failed. Neither fixed near-plane policy restored positive Bicycle PNG SSIM for any of the 12 methods.",
    9.7,
    14,
    grey,
)
h("Why the screen stopped")
p(
    "Release removed the RMS term for the last 2K updates. It was closest on Bicycle, with +0.0528 dB and -0.00366 LPIPS. Its PNG SSIM still fell by 0.000097 and clipped trainer SSIM fell by 0.000119. Omitting one view at a time produced only three quality wins out of 22. Six treatments passed Flowers."
)
p(
    "The orthogonal correction projected the SSIM gradient away from the RGB residual in 16 by 16 blocks. Its image-space constraint applies only to a first-order linearization. Shared 3D parameters and Adam can change the direction. Uniform projection lost more than 3 dB on both scenes. Weighting by persistent error reduced the damage but still lost PSNR."
)
note(
    "This is a completed negative screen. The selection rule worked as specified. More late loss-weight trials would add little evidence for the central claim.",
    True,
)
page(
    "09    /    Conclusions",
    "What the project establishes",
    "The main contribution is a controlled account of the quality and compute trade-off in this implementation. The strongest evidence is the matched nine-scene comparison and the documented exception under replication.",
)
h("How the evidence accumulated")
for title, s in [
    (
        "4J to 4Q",
        "PNG replay exposed differences between metric pipelines. The 4O, 4P and 4Q schedules reached the runtime target on both pilots, while the joint quality requirement remained unmet.",
    ),
    (
        "4R to 4T",
        "Seven of 18 arms cleared the 4R two-scene strict screen. None of the 4S candidates cleared all six repeat pairs. Four 4T arms, including Gain9, passed all six with PNG confirmation.",
    ),
    (
        "4U to 4Y",
        "Indoor transfer prompted near-plane calibration. The 4X replay passed eight pairs. The nine-scene 4Y run reached 2.10x, with seven quality wins and six joint wins. Flowers missed LPIPS and Counter missed PSNR.",
    ),
    (
        "4Z to 4AB",
        "No five-scene joint winner emerged in 4Z or 4AA. Both 4AB horizons passed quality on all five scenes once speed was advisory. Neither cleared 2x everywhere.",
    ),
    (
        "4AC and 4AD",
        "The unified 4AC search produced 108 endpoints, 98 new, with 598,000 additional updates. Reusing 15K and 19K states let 4AD stop after its first 80,000 updates. The two campaigns spent 678,000 new updates in total, excluding their historical inputs.",
    ),
]:
    p(title + "   /   " + s, 10.2, 14)
h("Limits and final measurement")
p(
    "Repeated use of development images makes the results exploratory. Only two scenes have extra seeds, and timing comes from separate training jobs on assigned GPUs. The archive contains scores and receipts. It cannot independently establish the visual cause of the Bicycle issue, remeasure GPU clocks or verify missing model tensors."
)
p(
    "A separate descriptive benchmark uses one frozen C3 schedule, seed 42, on all nine scenes. Each scene starts from initialization on all non-test cameras. Its 21,000 updates give 189,000 total. " + ("All 246 official targets matched both archived baselines. The development decision stands." if end else "Compare only when decoded target hashes match.")
)
if end:
    h("Where the gain came from")
    p("Against local FastGS, the five outdoor scenes gained 0.242 dB on average and reduced LPIPS by 0.06232. The four indoor scenes lost 0.037 dB on average despite a 0.265 dB gain over A06. Room was the only indoor PSNR win over FastGS. Bicycle gained the most overall (+0.632 dB) and Treehill lost the most (-0.326 dB).")
note(
    "A claim of faster training than FastGS requires matching hardware and timing boundaries. Even a favorable quality comparison cannot establish that claim."
)
page(
    "10    /    Sources",
    "Evidence and reproducibility",
    "The accompanying data folder contains CSV tables and JSON records. Use the editable report, data and build script together to regenerate this document.",
)
h("Primary sources")
p(
    "1. FastGS, Training 3D Gaussian Splatting in 100 Seconds. Table 1 reports the published Mip-NeRF 360 means. Table 16 lists individual scenes. Version 2, arXiv 2511.04283."
)
url = "https://arxiv.org/html/2511.04283v2#S5"
text(40, y, url, 10, "B", green)
pdf.linkURL(url, (40, H - y - 3, 320, H - y + 12))
md.append(url)
y += 23
p(
    "2. Graphdeco Gaussian Splatting evaluator, revision 54c035f7834b564019656c3e3fcc3646292f727d. Graphdeco PSNR, SSIM and LPIPS with VGG use decoded 8-bit target and prediction images. The local archive supplies the exact reference image hashes and per-view scores."
)
p(
    "3. Project source on the audit branch at 4512192661684d310036bdf24a59983e19881aae for the 4AD run. See docs/EXPERIMENT_LOG.md, docs/A07_4AC.md, docs/A07_4AD.md and the registered scripts. Archive checksums and entry counts appear in data/archive_index.csv."
)
h("Data guide")
for title, s in [
    (
        "Historical",
        "stage1_fastgs_vs_archived_a06.csv and fastgs_official.csv provide the local reference. stage2_comparisons.csv, stage3e_quality.csv, profile_timings.csv and transfer_comparisons.csv cover early tests.",
    ),
    (
        "Main result",
        "c3_pairs.csv gives 15 matched measurements, with A0 scores, timing, resource use and quality margins. paired_views.csv holds C3 and 4AD adaptive measurements and their clipped A0 differences.",
    ),
    (
        "Mechanisms",
        "4ac_summary.json includes the four-scene loss controls, nine-scene finalists and repeat tests. 4ad_screen.csv holds the 24 new adaptive rows. The full comparisons include multiple policies on the same checkpoints.",
    ),
    (
        "Audit",
        "The 21 review archives from 4J to 4AD passed CRC checks. The final audit replayed 324 comparisons from 4AC and 72 new comparisons from 4AD, including 984 new per-view observations across both fixed cutoffs. Reused controls are counted once.",
    ),
]:
    p(title + "   /   " + s, 10.2, 14.5)
note(
    "The compiled report distinguishes historical official data from development comparisons. "
    + (
        "The separate measurement follows on page 12."
        if end
        else "No official A07 score is available through 4AD."
    )
)


def plate(s, fas, a06, extra):
    global y
    from reportlab.lib.utils import ImageReader
    from PIL import Image

    mid = len(fas) // 2
    ref = fas[mid]
    row = next(x for x in a06 if x["view"] == ref["view"])
    imgs = [D / f"{s}_fastgs.png", D / f"{s}_a06.png", D / f"{s}_fastgs.png"]
    labels = ["Target", "A06", "FastGS"]
    values = [None, row, ref]
    if extra:
        with zipfile.ZipFile(sys.argv[1]) as z:
            name = f"official/{s}/examples/{mid:04d}.png"
            blob = z.read(name)
            score = json.loads(z.read(f"official/{s}/score/replay.json"))[mid]
            if hashlib.sha256(blob).hexdigest() != score["pair_sha256"]:
                raise ValueError("Changed render")
            imgs.append(io.BytesIO(blob))
            values.append({k: score["png_" + k] for k in keys})
            labels.append("C3")
    width = (515 - 5 * (len(imgs) - 1)) / len(imgs)
    text(40, y, s.title() + "    /    " + ref["view"], 10, "B", green)
    md.append("### " + s.title() + "   /   " + ref["view"])
    y += 9
    for idx, (img, label, d) in enumerate(zip(imgs, labels, values)):
        with Image.open(img) as pair:
            w = pair.width // 2
            hh = pair.height
            if (
                hashlib.sha256(
                    pair.convert("RGB").crop((0, 0, w, hh)).tobytes()
                ).hexdigest()
                != ref["target"]
            ):
                raise ValueError("Target mismatch")
        if idx == 3:
            img.seek(0)
        src = ImageReader(img) if idx == 3 else str(img)
        x = 40 + (width + 5) * idx
        for top, ht, zoom in [(y, 108, 1), (y + 110, 41, 3)]:
            pdf.saveState()
            h0 = width * hh / w
            ht = min(ht, h0 * zoom)
            clip = pdf.beginPath()
            clip.rect(x, H - top - ht, width, ht)
            pdf.clipPath(clip, stroke=0)
            pdf.drawImage(
                src,
                x + (width - width * zoom) / 2 - (width * zoom if idx else 0),
                H - top - (ht + h0 * zoom) / 2,
                width * 2 * zoom,
                h0 * zoom,
            )
            pdf.restoreState()
        caption = label + ("    " + fmt(d, "psnr", 2) + " dB" if d else "")
        text(x, y + 165, caption, 9, "B", navy)
        md.append(caption)
    y += 184


page(
    "11    /    Image evidence",
    "Matched camera examples",
    "Middle official camera in each selected scene. The upper row shows the scene and the strip below enlarges the center three times. Labels give per-view PNG PSNR. "
    + (
        "The last column comes from the separate benchmark."
        if end
        else "These are historical reference images. A07 test renders remain unavailable through 4AD."
    ),
)
for scene in ["room", "bonsai", "bicycle"]:
    plate(
        scene,
        [x for x in rows("fastgs_official") if x["scene"] == scene],
        [x for x in rows("a06_official") if x["scene"] == scene],
        end,
    )
p(
    "Source images share the same decoded target pixels. Examples illustrate appearance. Quantitative comparisons use the entire split.",
    9.4,
    13,
    grey,
)


if end:
    page(
        "12    /    Descriptive benchmark",
        "C3 on the official cameras",
        "This separate benchmark leaves the development verdict unchanged. All 246 camera names and decoded target hashes match the archived local FastGS scores.",
    )
    table(
        ["Scene", "PSNR", "SSIM", "LPIPS", "Time (s)", "FPS", "Count M"],
        [
            [
                r["scene"].title(),
                *scores(r),
                fmt(r, "seconds", 1),
                fmt(r, "fps_1080p", 1),
                f"{float(r['gaussians']) / 1e6:.3f}",
            ]
            for r in end
        ],
        [82, 66, 80, 72, 79, 62, 74],
    )
    h("Equal-scene means and signed changes")
    vals = [avg(end, "png_" + k) for k in keys]
    table(
        ["Method", "PSNR", "SSIM", "LPIPS"],
        [["C3", *[f"{x:.5f}" for x in vals]]]
        + [
            [n, *[f"{v - b:+.5f}" for v, b in zip(vals, ref)]]
            for n, ref in [
                ("C3 minus local FastGS", [avg(prior, "reference_" + k) for k in keys]),
                ("C3 minus archived A06", [avg(prior, "a06_" + k) for k in keys]),
                ("C3 minus published FastGS", [27.56, 0.797, 0.261]),
                ("C3 minus published Big", [27.93, 0.820, 0.216]),
            ]
        ],
        [218, 99, 99, 99],
        bold=(1,),
    )
    p(
        "Positive PSNR and SSIM changes and negative LPIPS changes favor C3. The local reference shares the target pixels and scorer. Published values are rounded external references."
    )
    p(
        f"Mean method time was {avg(end, 'seconds') / 60:.2f} min. Mean reported peak allocation was {avg(end, 'peak_bytes') / 2**30:.2f} GiB. The mean population was {avg(end, 'gaussians') / 1e6:.3f} million. See official_scenes.csv and official_pairs.csv for paired data."
    )
    h("Decision")
    p("C3 improved PSNR on five of nine scenes against local FastGS and on all nine against A06. The registered initial targets were 27.65 dB, 0.820 SSIM and 0.218 LPIPS. C3 fell short by 0.057 dB, 0.00306 SSIM and 0.00319 LPIPS. All three target tiers remain unmet.")
    note("One seed on two RTX A6000 workers, one GPU per scene. The local FastGS run used a GTX 1660 SUPER. The published timing used an RTX 4090. These results establish no speed ranking.")
print("page", num, "bottom", y)
assert y < 793
pdf.save()
(ROOT / ("A07_report" + suffix + ".md")).write_text(
    "\n\n".join(md) + "\n", encoding="utf-8"
)
