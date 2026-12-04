#!/usr/bin/env python3
"""Report figures from results/results.json and results/pr_curves.npz (written by evaluate.py)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = os.environ.get("MR_RESULTS", os.path.join(os.path.dirname(__file__), "..", "results"))
plt.rcParams.update({"font.size": 9, "legend.fontsize": 7.5})

SHORT = {
    "Epipolar (2 frames)": "Epipolar $(t,t{+}1)$",
    "Epipolar, gap 4": "Epipolar $(t,t{+}4)$",
    "Persistence (5 frames)": "Persistence $N{=}5$",
    "Persistence (5) + grouping": "Persistence + grouping",
    "Pers. (5) + grouping + depth": "Pers. + grouping + depth",
    "F from OXTS poses (2 frames)": "Epipolar, $F$ from OXTS",
    "Depth test only (gap 4) + grouping": "Depth only + grouping",
    "Pers. + grouping + robust persistent depth + object vote": "Robust depth + vote (new)",
}


def main(out=OUT):
    OUT = out
    res = json.load(open(os.path.join(OUT, "results.json")))
    curves = np.load(os.path.join(OUT, "pr_curves.npz"))
    tab = res["table"]

    fig, ax = plt.subplots(figsize=(3.6, 3.9))
    for m, st, col in [("Epipolar (2 frames)", "-", "C0"), ("Epipolar, gap 4", "--", "C1"),
                       ("Persistence (5 frames)", "-.", "C2"), ("Persistence (5) + grouping", "-", "C3"),
                       ("Pers. (5) + grouping + depth", "-", "C4"),
                       ("F from OXTS poses (2 frames)", ":", "C5"),
                       ("Pers. + grouping + robust persistent depth + object vote", "-", "k")]:
        c = curves[m]
        ax.plot(c[:, 1], c[:, 0], st, color=col, lw=1.4, label=f"{SHORT[m]} ({tab[m]['AP']:.2f})")
        ax.plot(tab[m]["R"], tab[m]["P"], "o", color=col, ms=4)
    t = tab["Depth test only (gap 4) + grouping"]
    ax.plot(t["R"], t["P"], "k*", ms=8, label=SHORT["Depth test only (gap 4) + grouping"])
    ax.set_xlabel("recall (moving points)")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=6.5, title="method (AP)",
              title_fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pr_curves.pdf"))

    fig, ax = plt.subplots(figsize=(3.6, 3.9))
    names = ["Epipolar (2 frames)", "Persistence (5) + grouping",
             "Depth test only (gap 4) + grouping", "Pers. (5) + grouping + depth",
             "Pers. + grouping + robust persistent depth + object vote"]
    w = 0.16
    for j, m in enumerate(names):
        ax.bar(np.arange(4) + (j - 2) * w, [b["R"] for b in res["lead"][m]], w, label=SHORT[m])
    ax.set_xticks(range(4), ["<0.5", "0.5-0.9", "0.9-1.1", ">1.1"])
    ax.set_xlabel(r"lead vehicle speed ratio $v_o/v_c$")
    ax.set_ylabel("recall of lead-vehicle points")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "lead_recall.pdf"))


if __name__ == "__main__":
    main()
