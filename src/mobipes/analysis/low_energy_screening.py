"""Rank held-out PhyNEO Water trimers and tetramers by interaction energy."""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, kendalltau
from mobipes.experiments.phyneo_transfer import run
from mobipes.analysis.cluster_figure_utils import (
    OUT, METHOD_COLORS, GRID_COLOR, draw_cluster, projection, hydrogen_edges,
    METHOD_STYLES, WORKFLOW_NEUTRAL, MODEL_WASH,
)


def screening():
    rows = []

    def record(order, seed, percent, ids, target, predictions):
        for name, values in predictions.items():
            rows.extend(zip([order]*len(ids), [seed]*len(ids), [percent]*len(ids),
                            [name]*len(ids), ids, target.cpu().numpy(), values.cpu().numpy()))

    run((3, 4), budgets=(5,), screening=record)
    frame = pd.DataFrame(rows, columns=["order", "seed", "budget", "method", "id", "reference", "prediction"])
    frame.to_csv(OUT / "screening_predictions.csv", index=False)
    metrics = []
    for (order, seed, method), group in frame.groupby(["order", "seed", "method"]):
        ref = group.reference.to_numpy()
        pred = group.prediction.to_numpy()
        k = max(1, int(np.ceil(.05 * len(ref))))
        truth = np.argsort(ref, kind="stable")[:k]
        for fraction in (.01, .025, .05, .10, .20, .30):
            count = max(1, int(np.ceil(len(ref) * fraction)))
            picked = np.argsort(pred, kind="stable")[:count]
            metrics.append(dict(order=order, seed=seed, method=method, fraction=fraction,
                                recall=len(np.intersect1d(truth, picked))/k,
                                spearman=spearmanr(ref, pred).statistic,
                                kendall=kendalltau(ref, pred).statistic,
                                low_energy_mae=np.abs(ref[truth]-pred[truth]).mean()))
    pd.DataFrame(metrics).to_csv(OUT / "screening_metrics.csv", index=False)


def plot():
    from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
    from mobipes.polarization import GeometryPolarization
    from matplotlib.ticker import PercentFormatter
    from matplotlib.text import Text
    from mobipes.data.datasets import load

    screen = pd.read_csv(OUT / "screening_metrics.csv")
    predictions = pd.read_csv(OUT / "screening_predictions.csv")
    colors = METHOD_COLORS
    plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6})
    screening_fig = plt.figure(figsize=(7.1, 5.25), facecolor="white")
    a = screening_fig.add_axes([.045, .65, .91, .30])
    b = screening_fig.add_axes([.095, .322, .29, .25])
    c = screening_fig.add_axes([.555, .322, .29, .25])
    rank = screening_fig.add_axes([.045, .042, .91, .17])
    for ax, letter, title in (
        (a, "a", "Low-energy configuration screening"), (b, "b", "PhyNEO 3-mer"),
        (c, "c", "PhyNEO 4-mer"), (rank, "d", "Ranking quality"),
    ):
        if ax in (a, rank):
            ax.set_axis_off()
            ax.text(0, 1.04, letter, transform=ax.transAxes, va="bottom", weight="bold", fontsize=10)
            ax.text(.027, 1.04, title, transform=ax.transAxes,
                    va="bottom", weight="bold", fontsize=9)
        else:
            ax.set_title(title, loc="left", pad=7, fontsize=9, fontweight="bold")
            ax.text(-.065, 1.04, letter, transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=10, weight="bold")
    a.set(xlim=(0, 24), ylim=(0, 6))

    def card(x, width, text, color):
        a.add_patch(FancyBboxPatch((x, 1), width, 4.6, boxstyle="round,pad=.08",
                                   facecolor=color, edgecolor="none"))
        a.text(x+.25, 5.1, text, weight="bold", fontsize=7.5)

    card(.1, 6, "Held-out candidates", WORKFLOW_NEUTRAL)
    card(6.6, 7.15, "MobiPES energy scoring", MODEL_WASH)
    card(14.25, 4.0, "Energy ranking", WORKFLOW_NEUTRAL)
    card(18.75, 5.0, "Reference verification", WORKFLOW_NEUTRAL)
    for x in (6.33, 14, 18.52):
        a.annotate("", (x+.20, 3.1), (x-.20, 3.1),
                   arrowprops=dict(arrowstyle="-|>", lw=.8, color="#667782"))
    for order, left in ((3, 1.65), (4, 4.6)):
        pool = load("phyneo", order)[0]
        ids = predictions[(predictions.order == order) & (predictions.seed == 101) &
                          (predictions.method == "MobiPES")].id.to_numpy()
        signatures = [(len({tuple(sorted((u, v))) for u, _, v in hydrogen_edges(pool[k])}), k)
                      for k in ids]
        for target, y in ((order, 3.95), (order-1, 2.26)):
            _, k = min(signatures, key=lambda item: abs(item[0]-target))
            draw_cluster(a, pool[k], (left, y), .26, projection(pool[k]))
        a.text(left, 1.20, f"{order}-mer", ha="center", fontsize=7)
    a.text(10.2, 4.38, r"$E_{\mathrm{pair}} + \Delta E_{\mathrm{pol}} + C_n f_\theta$", ha="center", fontsize=11)
    a.text(10.2, 3.75, r"$\Delta E_{\mathrm{pol}}=P(S)-\sum_{i<j}P(ij)$",
           ha="center", fontsize=7)
    for x, label in (
        (7.8, "Pairwise"),
        (10.2, "Many-body\npolarization"),
        (12.6, "Learned residual"),
    ):
        a.text(x, 1.8, label, ha="center", va="top", fontsize=6.0, linespacing=1.0)
    trimer_pool = load("phyneo", 3)[0]
    example_id = predictions[(predictions.order == 3) & (predictions.seed == 101) &
                             (predictions.method == "MobiPES")].sort_values("prediction").id.iloc[0]
    trimer = trimer_pool[example_id]
    basis = projection(trimer)
    pair_xy = draw_cluster(a, trimer[:2], (7.8, 2.78), .27, basis)
    a.plot(*pair_xy[:, 0].T, color=METHOD_COLORS["Pairwise"], lw=.8, zorder=0)
    xy = draw_cluster(a, trimer, (10.2, 2.76), .24, basis)
    with torch.no_grad():
        _, dipoles = GeometryPolarization().double().state(torch.as_tensor(trimer[None]).double())
    projected = (dipoles[0].numpy() @ basis)[:, :2]
    projected *= .55 / np.linalg.norm(projected, axis=1).max()
    for origin, direction in zip(xy[:, 0], projected):
        a.annotate("", origin+direction, origin, zorder=6,
                   arrowprops=dict(arrowstyle="->", color=METHOD_COLORS["MobiPES"], lw=.8,
                                   shrinkA=0, shrinkB=0, mutation_scale=7))
    xy = draw_cluster(a, trimer, (12.6, 2.76), .24, basis)
    for u, v in ((0, 1), (0, 2), (1, 2)):
        a.plot(*xy[[u, v], 0].T, color=METHOD_COLORS["MobiPES"], alpha=.6, lw=.8, zorder=0)
    ranks = predictions[(predictions.order == 3) & (predictions.seed == 101) &
                        (predictions.method == "MobiPES")].prediction.sort_values().to_numpy()
    energies = np.quantile(ranks, [0, .025, .1, .25, .5, .75, .95])
    heights = .38 + 2.05*(energies-energies.min())/np.ptp(energies)
    a.bar(np.linspace(14.65, 17.8, 7), heights, width=.36, bottom=1.85,
          color=[METHOD_COLORS["MobiPES"]]*2+["#C0C8CF"]*5)
    a.text(16.2, 1.37, "Lower → higher", ha="center", fontsize=6.5)
    a.add_patch(Polygon([[20.05, 4.17], [22.45, 4.17], [21.6, 3.16], [21.6, 2.78],
                         [20.9, 2.62], [20.9, 3.16]], closed=True, fc="#8395A4", ec="none"))
    a.text(21.25, 2.13, "Predicted top 5% candidates", ha="center", weight="bold",
           fontsize=6.15, color=METHOD_COLORS["MobiPES"])
    a.text(21.25, 1.55, "CCSD(T)/CBS", ha="center", fontsize=7)
    a.text(.15, .63, "Fit and validation budget: 5% of target labels",
           va="top", fontsize=6.5)
    a.text(23.75, .63, "Reference set: lowest 5% by reference energy",
           va="top", ha="right", fontsize=6.5)

    labels = {"MobiPES": "MobiPES", "Pairwise": "Pairwise",
              "Pairwise + polarization": "Pairwise + pol.",
              "Direct EquiformerV2 readout": "Direct EquiformerV2"}
    for ax, order in ((b, 3), (c, 4)):
        ax.axvline(5, color="#9ACCE5", lw=.8, ls="--")
        for method, label_y in zip(labels, (102, 81, 91, 70)):
            group = screen[(screen.order == order) & (screen.method == method) &
                           (screen.fraction <= .1)].groupby("fraction").recall.agg(["mean", "std"])
            budget = group.index*100
            values = group["mean"]*100
            color = colors[method]
            marker, line = METHOD_STYLES[method]
            ax.plot(budget, values, color=color, lw=1.55 if method == "MobiPES" else 1.15,
                    marker=marker, ls=line, ms=3.0, zorder=4 if method == "MobiPES" else 3)
            ax.fill_between(budget, values-group["std"]*100, values+group["std"]*100,
                            color=color, alpha=.10, linewidth=0)
            ax.annotate("Direct EqV2" if method.startswith("Direct") else labels[method], (10, values.iloc[-1]), (10.35, label_y),
                        color=color, fontsize=6.25, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", lw=.55, color=color), annotation_clip=False)
            if method == "MobiPES":
                score = values.loc[.05]
                ax.annotate(f"{score:.1f}%", (5, score), (3.8, 89),
                            color=color, ha="right", va="center", weight="bold", fontsize=8,
                            arrowprops=dict(arrowstyle="-", color=color, lw=.65))
        ax.set(xlim=(0, 10.15), ylim=(0, 108), xticks=(0, 2.5, 5, 7.5, 10),
               yticks=(0, 25, 50, 75, 100), xlabel="Reference-evaluation budget",
               ylabel="Recall of reference lowest 5%" if order == 3 else "")
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=None))
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="y", color=GRID_COLOR, lw=.55)

        focal = screen[(screen.order == order) & np.isclose(screen.fraction, .05)]
        means = focal.groupby("method").recall.mean()
        gain = 100*(means["MobiPES"]-means["Pairwise + polarization"])
        ax.text(.56, .24, f"+{gain:.1f} pp vs Pairwise + pol.", transform=ax.transAxes,
                color=colors["MobiPES"], weight="bold", fontsize=6.4)

    ranking = screen[np.isclose(screen.fraction, .05)].groupby(
        ["method", "order"])[["spearman", "kendall", "low_energy_mae"]].mean()
    rank.set(xlim=(0, 1), ylim=(0, 1))
    rank.text(.36, .85, "3-mer", ha="center", weight="bold")
    rank.text(.77, .85, "4-mer", ha="center", weight="bold")
    for offset in (0., .40):
        for x, label in ((.23, "Spearman ρ ↑"), (.36, "Kendall τ ↑"), (.49, "Low-energy MAE ↓")):
            rank.text(x+offset, .67, label, ha="center", fontsize=6.6)
    rank.add_patch(Rectangle((-.007, .465), .985, .125, fc=MODEL_WASH, ec="none", clip_on=False))
    for n, method in enumerate(labels):
        y = .52 - n*.13
        rank.text(0, y, labels[method], color=colors[method], fontsize=6.7,
                  weight="bold" if method == "MobiPES" else "normal")
        for order, offset in ((3, 0.), (4, .40)):
            best = ranking.xs(order, level="order").agg(
                {"spearman": "max", "kendall": "max", "low_energy_mae": "min"})
            for x, key in zip((.23, .36, .49), best.index):
                value = ranking.loc[(method, order), key]
                rank.text(x+offset, y, f"{value:.3f}", ha="center", fontsize=6.7,
                          color=colors[method], weight="bold" if value == best[key] else "normal")
    for artist in screening_fig.findobj(Text):
        artist.set_fontsize(artist.get_fontsize()*1.10)
    for suffix in ("pdf", "png", "svg"):
        screening_fig.savefig(OUT / f"figure5_screening.{suffix}", dpi=360 if suffix == "png" else None,
                              bbox_inches="tight", pad_inches=.08)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "plot"), nargs="?", default="run")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "plot":
        plot()
    else:
        screening()


if __name__ == "__main__":
    main()
