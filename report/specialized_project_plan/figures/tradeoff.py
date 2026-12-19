"""Rebuild the primary comparison from the original archived trainer metrics."""
from pathlib import Path
import json
from zipfile import ZipFile
import matplotlib as mpl
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
archive = out.parents[1] / "final_report/final_report_supplement.zip"
mpl.rcParams.update({"font.family":"Arial", "font.size":9, "pdf.fonttype":42,
                     "svg.fonttype":"none", "axes.spines.top":False,
                     "axes.spines.right":False, "axes.linewidth":0.8})
ink, accent = "#2d3142", "#bf4520"
fig, ax = plt.subplots(figsize=(6.25, 3.18))
fig.subplots_adjust(left=.115, bottom=.18, right=.975, top=.96)
ax.set(xlim=(43,66), ylim=(-.07,.85), xticks=[45,50,55,60,65],
       xlabel="Reduction in final Gaussian count (%)",
       ylabel="Change in mean PSNR (dB)")
ax.axhline(0, color="#4f5d75", lw=.8, ls="--")

ax.set_axisbelow(True)
with ZipFile(archive) as z:
    for scene, offset in zip(["room","counter","kitchen","bonsai","matte"],
                             [(8,0),(-8,0),(-8,0),(8,2),(-8,7)]):
        arms = json.loads(z.read(f"results/week12_comparison_20261119/{scene}_pair.json"))["arms"]
        a,b = [arms[k]["metrics"] for k in ("B00","A05_absgrad")]
        x,y = 100*(1-b["num_GS"]/a["num_GS"]), b["psnr"]-a["psnr"]
        local = scene == "matte"
        ax.scatter(x,y,s=38,marker="D" if local else "o",color=accent if local else ink,zorder=3)
        ax.annotate("Museum matte" if local else scene.title(),(x,y),xytext=offset,
                    textcoords="offset points",ha="left" if offset[0]>0 else "right",
                    va="center",color=accent if local else ink)
        print(scene,round(x,2),round(y,3))
fig.savefig(out / "tradeoff.svg")
fig.savefig(out / 'tradeoff.pdf')
fig.savefig(out / 'tradeoff.png', dpi=350)

