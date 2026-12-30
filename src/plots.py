"""Figures use aggregate statistics only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

INK, MUTED, RULE = "#142F45", "#435E70", "#D9E3E8"
TEAL, RUST = "#006D69", "#B94625"


def draw_auc(metrics, path):
    fig = plt.figure(figsize=(10.6, 4.95))
    ax = fig.add_axes([.285, .22, .435, .56])
    fig.text(.035, .90, "How well do the scores separate the two labels?",
             size=17, weight="bold", color=INK)
    fig.legend(handles=[Line2D([], [], marker=m, color=c, lw=2, label=l)
                        for m, c, l in [("o", TEAL, "Cough audio"), ("D", RUST, "Collection details")]],
               loc="upper left", bbox_to_anchor=(.025, .87), ncol=2, frameon=False, fontsize=10)
    ax.set_xlim(.2, 1.01)
    ax.set_ylim(-.54, 2.54)
    ax.set_xticks([.2, .3, .4, .5, .6, .7, .8, .9, 1])
    ax.set_yticks([])
    ax.tick_params(colors=MUTED, length=0, labelsize=9, pad=6)
    ax.xaxis.grid(color=RULE, lw=.7)
    ax.axvline(.5, color=MUTED, ls="--", lw=1.15)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("ROC AUC", color=INK, labelpad=8, weight="bold", fontsize=10)
    for y in (.5, 1.5):
        ax.plot([-.57, 1.55], [y, y], transform=ax.get_yaxis_transform(), clip_on=False,
                color=RULE, lw=.8)
    labels = {"all": "All folders", "restricted": "Three clips, earlier batch",
              "transfer": "Later batch held out"}
    for row, (design, label) in enumerate(labels.items()):
        d = metrics.loc[metrics.design == design].set_index("model")
        y = 2 - row
        ax.text(-.57, y + .13, label, transform=ax.get_yaxis_transform(), fontsize=10.8,
                color=INK, weight="bold", va="center")
        ax.text(-.57, y - .15, f"{d.loc['audio', 'n']:.0f} folders, {d.loc['audio', 'copd']:.0f} COPD",
                transform=ax.get_yaxis_transform(), fontsize=9.5, color=MUTED, va="center")
        for model, direction, color, marker in [("audio", 1, TEAL, "o"), ("process", -1, RUST, "D")]:
            r = d.loc[model]
            yp = y + .16 * direction
            ax.errorbar(r.auc, yp, xerr=[[r.auc - r.auc_low], [r.auc_high - r.auc]], color=color,
                        fmt=marker, lw=2, ms=7, capsize=3)
            ax.text(1.05, yp, f"{r.auc:.3f}   ({r.auc_low:.3f}–{r.auc_high:.3f})",
                    va="center", transform=ax.get_yaxis_transform(), fontsize=10, color=color,
                    weight="bold" if model == "audio" else "normal")
    fig.text(.035, .035, "Bars show 95% bootstrap intervals for fixed held-out scores. "
             "The dashed line marks chance ranking (0.50).", fontsize=9.7, color=MUTED)
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


def draw_inventory(g, path):
    fig, ax = plt.subplots(figsize=(9.6, 3.7))
    fig.subplots_adjust(left=.16, right=.93, bottom=.22, top=.74)
    fig.text(.035, .87, "Three recordings per folder were much more common in controls",
             fontsize=14, color=INK, weight="bold")
    for y, label in [(1, "Healthy"), (0, "COPD")]:
        subset = g.loc[g.label == label]
        n = (subset.clips == 3).sum()
        ax.barh(y, 1, height=.50, color="#E6EEF2")
        ax.barh(y, n / len(subset), height=.50, color=TEAL)
        ax.text(.025, y, f"{n} of {len(subset)}   ({n / len(subset):.1%})", color="white",
                weight="bold", va="center", size=11)
    ax.set_yticks([0, 1], ["COPD", "Healthy"], fontsize=11, weight="bold")
    ax.set_ylim(-.55, 1.55)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.tick_params(length=0, colors=INK, pad=8)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Share of folders with exactly three clips", labelpad=9, color=MUTED)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
