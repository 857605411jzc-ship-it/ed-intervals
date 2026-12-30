"""Plot coverage and threshold comparisons from aggregate estimates."""

from decimal import Decimal, ROUND_HALF_UP

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image


colors = ["#114D77", "#AA430E"]
markers = ["o", "s"]
faces = [colors[0], "white"]
styles = ["-", (0, (4, 1.8))]
grey, black, grid = "#46525D", "#172129", "#D3DADE"
sources = ["NHAMCS", "Stanford"]
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9.5, "axes.edgecolor": grey,
    "axes.labelcolor": black, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .65, "xtick.color": grey, "ytick.color": grey,
    "text.color": black, "xtick.major.size": 3, "ytick.major.size": 0,
    "xtick.major.width": .65, "xtick.direction": "out", "lines.linewidth": 1.5,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.dpi": 600,
    "savefig.facecolor": "white", "path.simplify": False,
})


def label(value):
    return str(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def save(fig, name):
    fig.savefig(name, dpi=600)
    with Image.open(name) as image:
        rgb = image.convert("RGB")
    rgb.save(name, dpi=(600, 600), optimize=True)
    plt.close(fig)


def curves(minutes, overall):
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 3.8))
    fig.subplots_adjust(left=.092, right=.975, top=.788, bottom=.262, wspace=.155)
    panels = [("fix", "All visits with boarding >4 h"),
              ("cond", "Visits still boarding at each minute")]
    for j, (key, title) in enumerate(panels):
        ax = axes[j]
        ax.set(xlim=(0, 182), ylim=(0, 70), xticks=[1, 15, 30, 60, 90, 120, 180],
               yticks=range(0, 71, 10))
        ax.grid(axis="y", lw=.55, color=grid)
        ax.axvline(60, color="#5E6970", lw=.85, ls=(0, (2.5, 2.5)), zorder=1)
        ax.set_title("AB"[j] + "   " + title, loc="left", fontsize=10.4,
                     fontweight="bold", pad=8)
        for tick in ax.get_xticklabels():
            if tick.get_text() == "60":
                tick.set_fontweight("bold")
                tick.set_color(black)
        for i, source in enumerate(sources):
            rows = minutes[(minutes.src == source) & (minutes.group == "adult")]
            anchor = rows.loc[rows.t == 60, key].item()
            if source == "Stanford":
                rows = rows.round(6)
            t, y = rows.t.to_numpy(), rows[key].to_numpy()
            assert np.array_equal(t, np.arange(1, 181))
            ax.fill_between(t, rows[key+"_lo"], rows[key+"_hi"],
                            facecolor=colors[i], alpha=[.17, .24][i], lw=0)
            ax.plot(t, y, color=colors[i], lw=1.45, ls=styles[i], zorder=3)
            ax.plot(60, y[59], marker=markers[i], mfc=faces[i], mec=colors[i],
                    ms=4.6, mew=1.25, zorder=4)
            ax.annotate(label(anchor)+"%", (60, y[59]), xytext=[(6,14), (-6,-14)][i],
                        textcoords="offset points", color=colors[i], weight="bold",
                        fontsize=9.2, va="center", ha=["left", "right"][i])
    axes[0].set_ylabel("Still boarding and uncounted (%)", labelpad=4)
    handles = [Line2D([0], [0], color=colors[i], ls=styles[i], marker=markers[i],
                      ms=4, mfc=faces[i], mew=1.1, label=name)
               for i, name in enumerate(sources)]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .943), ncol=2,
               handlelength=2.75, handletextpad=.7, columnspacing=3.5, fontsize=10,
               frameon=False)
    fig.text(.533, .133, "Minutes after 4 hours of boarding", fontsize=9.8, ha="center")
    fig.add_artist(Line2D([.027, .98], [.104, .104], color="#9AA8AF", lw=.6))
    a, b = [label(overall.loc[(s, "adult", 240), "lat"]) for s in sources]
    fig.text(.5, .044, f"Of visits uncounted for 60 min, {a}% in NHAMCS and "
             f"{b}% at Stanford later exceeded 8 h in the ED.",
             ha="center", va="center", fontsize=9.1)
    save(fig, "coverage.png")


def comparison(overall):
    fig = plt.figure(figsize=(6.75, 3.58))
    ax = fig.add_axes([.331, .134, .399, .742])
    ax.set(xlim=(0, 80), ylim=(-.6, 8.45), xticks=np.arange(0, 81, 20), yticks=[])
    ax.spines.left.set_visible(False)

    def text(x, y, value, **style):
        ax.text((x-.331)/.399, y, value, transform=ax.get_yaxis_transform(),
                va="center", clip_on=False, **style)

    for x, title, align in [(.016, "Source", "left"), (.22, "Boarding", "center"),
                            (.535, "Percentage of visits", "center"),
                            (.872, "Estimate, % (95% CI)", "center")]:
        text(x, 9.48, title, fontsize=9.3, ha=align, weight="bold")
    fig.add_artist(Line2D([.01, .99], [.925, .925], color=grey, lw=.7))
    panels = [("miss", "Missed at ED departure"),
              ("cond", "Uncounted for the next hour among those still boarding at its end")]
    for j, (key, title) in enumerate(panels):
        top = 8.34 - 4.95*j
        text(.015, top, "AB"[j] + "   " + title, fontsize=9.7, ha="left", weight="bold")
        for x in ax.get_xticks():
            ax.plot([x, x], [top-3.9, top-.56], lw=.6, color=grid, zorder=1)
        for i, source in enumerate(sources):
            center = top - 1.27 - i*1.66
            text(.016, center, source, fontsize=9.25)
            for h, y in [(4, center-.365), (3, center+.365)]:
                row = overall.loc[(source, "older", 60*h)]
                lo, pt, hi = row[key+"_lo"], row[key], row[key+"_hi"]
                text(.22, y, f">{h} h", fontsize=9.4, ha="center")
                ax.errorbar(pt, y, xerr=[[pt-lo], [hi-pt]], color=colors[i],
                            marker=markers[i], ms=[4.2, 3.2][i], mfc=faces[i],
                            mew=.94, elinewidth=1.15, capsize=2.8, zorder=3)
                text(.872, y, f"{label(pt)} ({label(lo)}–{label(hi)})",
                     fontsize=9.4, ha="center")
    fig.add_artist(Line2D([.01, .99], [.52, .52], color=grid, lw=.6))
    save(fig, "older_adults.png")


if __name__ == "__main__":
    estimates = pd.read_csv("overall.csv", index_col=["src", "group", "cut"])
    curves(pd.read_csv("minutes.csv"), estimates)
    comparison(estimates)
