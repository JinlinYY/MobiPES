"""Relax held-out q-AQUA trimers under bounded Cartesian displacements."""
import argparse
import atexit
import os
import subprocess
from pathlib import Path
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from mobipes.analysis.q_aqua_paper_figures import fit_trimer_model
from mobipes.features import hydrogen_bonds
from mobipes.analysis.cluster_figure_utils import (
    OUT, METHOD_COLORS, GRID_COLOR, draw_cluster, projection, hydrogen_edges,
    MUTED_INK, PAIR_LINK_COLOR,
)

REFERENCE = Path("results/figure_reproduction/reference_work").resolve()
METHODS = ("Pairwise", "MobiPES", "q-AQUA")
LEFT, RIGHT = np.triu_indices(9, 1)
MIN_DISTANCE = np.where(LEFT//3 == RIGHT//3,
                        np.where(LEFT % 3 == 0, .75, 1.10),
                        np.where((LEFT % 3 == 0) & (RIGHT % 3 == 0), 2.30, 1.20))


def clearance(x):
    atoms = x.reshape(9, 3)
    displacement = atoms[LEFT]-atoms[RIGHT]
    return np.einsum("ij,ij->i", displacement, displacement)-MIN_DISTANCE**2


def clearance_jacobian(x):
    atoms = x.reshape(9, 3)
    displacement = 2*(atoms[LEFT]-atoms[RIGHT])
    jacobian = np.zeros((len(LEFT), 9, 3))
    jacobian[np.arange(len(LEFT)), LEFT] = displacement
    jacobian[np.arange(len(LEFT)), RIGHT] = -displacement
    return jacobian.reshape(len(LEFT), 27)


def local_objective(x, method, model):
    margins = clearance(x)
    if np.any(margins < -.05):
        violations = np.minimum(margins + .05, 0)
        return 1e4*(1+violations @ violations), 2e4*(violations @ clearance_jacobian(x))
    return energy_gradient(x, method, model)


@lru_cache(maxsize=1)
def reference_process():
    exe = Path(os.environ.get("MOBIPES_QAQUA_SCAN", REFERENCE / "qAQUA_v1/src/scan3.exe")).resolve()
    if not exe.is_file():
        raise FileNotFoundError("Set MOBIPES_QAQUA_SCAN to the q-AQUA scan3 executable (see docs/structure_exploration.md).")
    compiler_bin = REFERENCE / "compiler/Library/mingw-w64/bin"
    env = dict(os.environ, PATH=str(compiler_bin) + os.pathsep + os.environ["PATH"],
               GFORTRAN_UNBUFFERED_ALL="y")
    proc = subprocess.Popen([str(exe)], cwd=exe.parent, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, env=env)
    atexit.register(proc.kill)
    return proc


def reference(positions):
    coords = positions.reshape(-1, 3, 3, 3)
    ordered = np.concatenate((coords[:, :, 1:].reshape(-1, 6, 3), coords[:, :, 0]), axis=1)
    proc = reference_process()
    values = []
    for batch in np.array_split(ordered.reshape(-1, 27), (len(coords)+31)//32):
        proc.stdin.write("".join(" ".join(map(str, row)) + "\n" for row in batch))
        proc.stdin.flush()
        values.extend(proc.stdout.readline() for _ in batch)
    values = np.loadtxt(values, ndmin=2)
    if values.shape != (len(coords), 2) or not np.isfinite(values).all():
        raise ValueError(f"Invalid q-AQUA output for {len(coords)} configurations")
    return values[:, 1], values[:, 0]


def energy_gradient(x, method, model, step=1e-4):
    delta = np.eye(x.size) * step
    total, third = reference(np.vstack((x, x+delta, x-delta)))
    values = total if method == "q-AQUA" else total-third
    gradient = (values[1:28]-values[28:])/(2*step)
    energy = values[0]
    if method == "MobiPES":
        coords = torch.tensor(x.reshape(1, 3, 3, 3), device="cuda",
                              dtype=torch.float32, requires_grad=True)
        correction = model(coords)[0, 3]
        gradient += torch.autograd.grad(correction, coords)[0].detach().cpu().numpy().ravel()
        energy += float(correction.detach())
    return energy, gradient


def relax(x, method, model):
    history = [x.copy()]
    result = minimize(local_objective, x, args=(method, model), method="SLSQP",
                      jac=True, callback=lambda q: history.append(q.copy()),
                      bounds=list(zip(x-.12, x+.12)),
                      constraints={"type": "ineq", "fun": clearance,
                                   "jac": clearance_jacobian},
                      options={"ftol": 1e-8, "maxiter": 200})
    history = [q for q in history if clearance(q).min() >= -1e-5]
    feasible = clearance(result.x).min() >= -1e-5
    endpoint = result.x if feasible else history[-1]
    return result, history, endpoint, feasible


def objective_example():
    model, coords, _, ids, *_ = fit_trimer_model()
    sample = 3211
    if sample not in ids:
        raise ValueError("Expected a held-out trimer")
    x = coords[sample].cpu().numpy().astype(float).ravel()
    rows = []
    for method in METHODS:
        _, history, endpoint, _ = relax(x, method, model)
        if not np.array_equal(history[-1], endpoint):
            history.append(endpoint)
        total, third = reference(np.asarray(history))
        values = total if method == "q-AQUA" else total-third
        if method == "MobiPES":
            with torch.no_grad():
                positions = torch.as_tensor(np.asarray(history), device="cuda", dtype=torch.float32)
                values += model(positions.reshape(-1, 3, 3, 3))[:, 3].cpu().numpy()
        rows.extend((sample, method, i, value-values[0]) for i, value in enumerate(values))
    pd.DataFrame(rows, columns=["id", "method", "iteration", "delta_objective"]).to_csv(
        OUT / "optimization_objectives_3211.csv", index=False)


def structure(dynamics):
    model, coords, _, ids, *_ = fit_trimer_model()
    # Select geometrically compact, near-equilibrium starts before comparing methods.
    test = coords[ids].cpu().numpy()
    oo = np.linalg.norm(test[:, [0, 0, 1], 0]-test[:, [1, 2, 2], 0], axis=-1)
    oh = np.linalg.norm(test[:, :, 1:]-test[:, :, :1], axis=-1)
    eligible = (oo.min(1)>2.55) & (oo.max(1)<3.8) & (oh.min((1, 2))>.88) & (oh.max((1, 2))<1.08)
    picked = np.flatnonzero(eligible)
    picked = np.array([i for i in picked if np.all(clearance(test[i]) >= 0)], dtype=int)
    rng = np.random.default_rng(101)
    starts = rng.choice(picked, min(12, len(picked)), replace=False)
    if not len(starts):
        raise ValueError("No compact held-out starting geometries")
    rows, paths, force_rows, endpoints = [], [], [], []
    for start in starts:
        x = test[start].astype(float).ravel()
        sample = ids[start]
        reference_energy, reference_grad = energy_gradient(x, "q-AQUA", model)
        for method in METHODS:
            _, initial_grad = energy_gradient(x, method, model)
            force_rows.append((sample, method, np.abs(initial_grad-reference_grad).mean()))
            result, history, endpoint, feasible = relax(x, method, model)
            ref, grad = energy_gradient(endpoint, "q-AQUA", model)
            _, topology = hydrogen_bonds(torch.tensor(endpoint.reshape(1, 3, 3, 3)))
            rows.append((sample, method, result.success and feasible, result.nit, reference_energy,
                         ref, np.sqrt(np.mean(grad**2)), int(topology[0]),
                         np.max(np.abs(endpoint-x)) >= .12-1e-6 or clearance(endpoint).min() < 1e-5,
                         str(result.message) if feasible else "Infeasible termination; last feasible iterate"))
            if not np.array_equal(history[-1], endpoint):
                history.append(endpoint)
            ref_path, _ = reference(np.asarray(history))
            paths.extend((sample, method, i, e) for i, e in enumerate(ref_path))
            endpoints.append(endpoint)
        print("Relaxed", sample, flush=True)
    pd.DataFrame(rows, columns=["id", "method", "converged", "iterations", "initial_reference",
                                "reference_energy", "reference_force_rms", "hydrogen_bond_edges",
                                "bound_active", "termination"]).to_csv(OUT / "optimization.csv", index=False)
    pd.DataFrame(paths, columns=["id", "method", "iteration", "reference_energy"]).to_csv(
        OUT / "optimization_paths.csv", index=False)
    pd.DataFrame(force_rows, columns=["id", "method", "force_mae"]).to_csv(
        OUT / "reference_forces.csv", index=False)
    np.save(OUT / "optimized_coordinates.npy", np.asarray(endpoints).reshape(-1, 3, 3, 3))
    if dynamics:
        nve(endpoints[2], model)


def nve(x0, model):
    mass = np.repeat(np.tile([15.999, 1.008, 1.008], 3), 3)
    conversion = 4.184e-4  # (kcal/mol)/amu to (angstrom/fs)^2
    rng = np.random.default_rng(101)
    velocity = rng.normal(size=27) * np.sqrt(conversion * .001987204 * 50 / mass)
    velocity = (velocity.reshape(9, 3) -
                np.average(velocity.reshape(9, 3), axis=0, weights=mass[::3])).ravel()
    rows = []
    for method in METHODS:
        for dt in (.1, .2):
            x, v = x0.copy(), velocity.copy()
            energy, grad = energy_gradient(x, method, model)
            for i in range(round(20/dt)+1):
                oo = x.reshape(3, 3, 3)[:, 0]
                distances = np.linalg.norm(oo[[0, 0, 1]]-oo[[1, 2, 2]], axis=1)
                kinetic = .5 * np.dot(mass, v*v)/conversion
                _, topology = hydrogen_bonds(torch.tensor(x.reshape(1, 3, 3, 3)))
                rows.append((method, dt, i*dt, energy+kinetic, *distances, int(topology[0])))
                if i*dt >= 20:
                    break
                v -= .5*dt*conversion*grad/mass
                x += dt*v
                energy, grad = energy_gradient(x, method, model)
                v -= .5*dt*conversion*grad/mass
    pd.DataFrame(rows, columns=["method", "dt_fs", "time_fs", "total_energy", "OO12", "OO13",
                                "OO23", "hydrogen_bond_edges"]).to_csv(OUT / "nve.csv", index=False)


def hydrogen_edge_count(x):
    return len({tuple(sorted((donor, acceptor))) for donor, _, acceptor in hydrogen_edges(x)})


def hydrogen_transition_matrices(opt, starts, endpoints):
    matrices = np.zeros((len(METHODS), 4, 4), dtype=int)
    for k, method in enumerate(METHODS):
        for row in np.flatnonzero(opt.method == method):
            before = hydrogen_edge_count(starts[int(opt.id.iloc[row])])
            after = hydrogen_edge_count(endpoints[row])
            matrices[k, before, after] += 1
    if not np.all(matrices.sum(axis=(1, 2)) == 12):
        raise ValueError("Expected 12 paired starts per model")
    return matrices


def draw_transition_matrices(fig, axes, bar_axes, matrices, colors):
    from matplotlib.colors import LinearSegmentedColormap

    vmax = int(matrices.max())
    scale = LinearSegmentedColormap.from_list(
        "transition_count", ("#F4F8FB", "#9FC4DA", "#397FA8", "#174F78"))
    for ax, method, matrix in zip(axes, METHODS, matrices):
        image = ax.imshow(matrix, cmap=scale, vmin=0, vmax=vmax)
        for row, col in np.ndindex(4, 4):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center",
                    color="white" if matrix[row, col] > .65*vmax else "#283640")
        ax.set(xticks=range(4), yticks=range(4), xlabel="Endpoint edges")
        ax.set_title(method, color=colors[method], weight="bold")
    axes[0].set_ylabel("Initial edges")
    cbar = fig.colorbar(image, cax=bar_axes, ticks=range(vmax+1))
    cbar.ax.set_title("Count", fontsize=6.3, pad=4)


def plot():
    from matplotlib.text import Text
    from mobipes.data.datasets import load

    opt = pd.read_csv(OUT / "optimization.csv")
    endpoints = np.load(OUT / "optimized_coordinates.npy")
    colors = METHOD_COLORS
    plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6})
    relaxation_fig = plt.figure(figsize=(7.1, 5.25), facecolor="white")
    d = relaxation_fig.add_axes([.045, .55, .91, .40])
    endpoint_energy = relaxation_fig.add_axes([.10, .16, .36, .30])
    e = relaxation_fig.add_axes([.595, .16, .355, .30])
    for ax, letter, title in (
        (d, "a", "Constrained local geometry relaxation"),
        (endpoint_energy, "b", "Endpoint reference energy"),
        (e, "c", "Endpoint reference force"),
    ):
        if ax is d:
            ax.set_axis_off()
            ax.text(0, 1.04, letter, transform=ax.transAxes, va="bottom", weight="bold", fontsize=10)
            ax.text(.055, 1.04, title, transform=ax.transAxes,
                    va="bottom", weight="bold", fontsize=9)
        else:
            ax.set_title(title, loc="left", pad=7, fontsize=9, fontweight="bold")
            ax.text(-.065, 1.04, letter, transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=10, weight="bold")
    d.set(xlim=(0, 24), ylim=(0, 7))
    sample = 3211
    starts = load("q-aqua", 3)[0].astype(np.float32).astype(float)
    initial = starts[sample]
    example = opt[opt.id == sample]
    if tuple(example.method) != METHODS:
        raise ValueError("Expected all three original endpoints for ID 3211")
    basis = projection(initial)
    origin = initial[:, 0].mean(0)
    geometries = [initial, *endpoints[example.index]]
    names = ["Initial geometry", *(f"{method}\nconstrained endpoint" for method in METHODS)]
    pairs = np.triu_indices(3, 1)
    for center, name, q in zip((3, 9, 15, 21), names, geometries):
        xy = draw_cluster(d, q, (center, 4.57), .73, basis, origin)
        for index, point in enumerate(xy[:, 0]):
            offset = point - xy[:, 0].mean(0)
            label = point + .24*offset/np.linalg.norm(offset) + np.array([.18, .28])
            d.text(*label, f"M{index+1}", fontsize=6, ha="center", va="center", color="#4B5660")
        color = colors.get(name.split()[0], "#303F49")
        d.text(center, 2.80, name, ha="center", va="center", weight="bold", fontsize=7, color=color, linespacing=.96)
        distances = np.linalg.norm(q[pairs[0], 0]-q[pairs[1], 0], axis=1)
        for k, (pair, distance) in enumerate(zip(zip(*pairs), distances)):
            d.text(center, 2.02-.39*k, f"d{pair[0]+1}{pair[1]+1}  {distance:.3f} Å",
                   ha="center", fontsize=6.6)
        d.text(center, .76, f"H-bond edges: {hydrogen_edge_count(q)}", ha="center",
               color=METHOD_COLORS["MobiPES"], fontsize=6.6)
    d.text(.1, .11, "Test ID 3211 · common projection and scale · ±0.12 Å per coordinate",
           fontsize=6.4, color=MUTED_INK)

    matrices = hydrogen_transition_matrices(opt, starts, endpoints)
    if not all(np.array_equal(matrices[0], m) for m in matrices[1:]):
        raise ValueError("Reassess main-text placement: hydrogen-bond matrices now differ")
    matrix_fig, axes = plt.subplots(1, 3, figsize=(6.35, 2.48))
    matrix_fig.subplots_adjust(left=.10, right=.92, bottom=.24, top=.80, wspace=.31)
    bar_axes = matrix_fig.add_axes([.945, .24, .016, .56])
    draw_transition_matrices(matrix_fig, axes, bar_axes, matrices, colors)
    matrix_fig.suptitle("Hydrogen-bond edge transitions", fontsize=10, weight="bold")
    matrix_fig.text(.10, .022, "12 starts per matrix · H···O ≤ 2.5 Å; D–H···A ≥ 150°", fontsize=7)
    for artist in matrix_fig.findobj(Text):
        artist.set_fontsize(artist.get_fontsize()*1.16)
    for suffix in ("pdf", "png"):
        matrix_fig.savefig(OUT / f"si_hydrogen_bond_transitions.{suffix}", dpi=360)

    rerun_fig, rerun = plt.subplots(figsize=(3.5, 2.45), layout="constrained")
    for method, group in pd.read_csv(OUT / "optimization_objectives_3211.csv").groupby("method"):
        rerun.plot(group.iteration, group.delta_objective, label=method, color=colors[method], lw=1.15)
    rerun.axhline(0, color="#A8B3BE", lw=.6, ls="--")
    rerun.set(title="Test ID 3211 · independent rerun", xlabel="Feasible SLSQP iterate",
              ylabel="Own Δenergy (kcal/mol)")
    rerun.legend(frameon=False, fontsize=6.2)
    rerun_fig.savefig(OUT / "si_optimization_objectives_3211.pdf")

    for _, group in opt.groupby("id", sort=False):
        values = group.set_index("method").loc[list(METHODS)].reference_energy
        endpoint_energy.plot(range(3), values, color="#D5DDE2", lw=.48, zorder=1)
        for j, method in enumerate(METHODS):
            endpoint_energy.scatter(j, values[method], color=colors[method], s=8, zorder=2)
    for j, method in enumerate(METHODS):
        values = opt.loc[opt.method == method, "reference_energy"]
        lo, mid, hi = np.quantile(values, [.25, .5, .75])
        endpoint_energy.errorbar(j+.16, mid, yerr=[[mid-lo], [hi-mid]], fmt="D",
                                 color=colors[method], capsize=3, lw=1.7, ms=4, zorder=4)

    endpoint_energy.set(xlim=(-.27, 2.63), xticks=range(3), xticklabels=[f"{m}\n{opt.loc[opt.method == m, 'reference_energy'].median():.3f}"
                                     for m in METHODS],
                        ylabel="q-AQUA energy (kcal/mol)")
    endpoint_energy.grid(axis="y", color=GRID_COLOR, lw=.55)

    for _, group in opt.groupby("id", sort=False):
        values = group.set_index("method").loc[list(METHODS)].reference_force_rms
        e.plot(range(3), values, color="#D5DDE2", lw=.48, zorder=1)
        for j, method in enumerate(METHODS):
            e.scatter(j, values[method], color=colors[method], s=8, alpha=.65, zorder=2)
    ticks = []
    for j, method in enumerate(METHODS):
        v = opt[opt.method == method]
        lo, mid, hi = np.quantile(v.reference_force_rms, [.25, .5, .75])
        e.errorbar(j+.16, mid, yerr=[[mid-lo], [hi-mid]], fmt="D",
                   color=colors[method], capsize=3, lw=1.8, ms=4, zorder=4)
        ticks.append(f"{method}\n{mid:.3f}\n{v.bound_active.sum()}/{len(v)}\nconstraint active")
    e.set(xlim=(-.27, 2.63), xticks=range(3), xticklabels=ticks,
          ylabel="q-AQUA force RMS (kcal/mol/Å)")
    e.tick_params(axis="x", labelsize=6.4)
    e.grid(axis="y", color=GRID_COLOR, lw=.55)
    relaxation_fig.text(.045, .045, "Endpoints: 12 paired starts, all reevaluated with the same full q-AQUA potential.",
                        fontsize=6.5, color=MUTED_INK)
    relaxation_fig.text(.045, .024, "Diamonds and axis values: medians; bars: IQR. H-bonds: H···O ≤ 2.5 Å, D–H···A ≥ 150°.",
                        fontsize=6.5, color=MUTED_INK)
    for artist in relaxation_fig.findobj(Text):
        artist.set_fontsize(artist.get_fontsize()*1.10)
    relaxation_fig.savefig(OUT / "figure6_relaxation.pdf")
    relaxation_fig.savefig(OUT / "figure6_relaxation.png", dpi=360)


    # Group the two endpoint metrics in panel b, with independent units.
    relaxation_fig.set_size_inches(9.0, 5.4)
    d.clear()
    d.set_position([.035, .083, .411, .848])
    d.set_axis_off()
    d.set(xlim=(0, 12), ylim=(-.97, 11.83), aspect="equal")
    for (cx, cy), name, q in zip(((3, 11.1), (9, 11.1), (3, 3.31), (9, 3.31)),
                                  names, geometries):
        xy = draw_cluster(d, q, (cx, cy), .83, basis, origin)
        oxygen = xy[:, 0]
        center = oxygen.mean(axis=0)
        offsets = ((-.30, .27), (.34, -.08), (.32, .22))
        for k, (point, offset) in enumerate(zip(oxygen, offsets)):
            d.text(*(point+offset), f"M{k+1}", ha="center", va="center", color="#4B5660")
        distances = np.linalg.norm(q[pairs[0], 0]-q[pairs[1], 0], axis=1)
        for (u, v), distance in zip(zip(*pairs), distances):
            start, end = oxygen[[u, v]]
            delta = end-start
            x, y = (start+end)/2
            inward = center - np.array([x, y])
            inward /= np.linalg.norm(inward)
            d.plot(*oxygen[[u, v]].T, color="#929CA5", lw=.65,
                   ls=(0, (1.2, 2)), zorder=0)
            angle = np.degrees(np.arctan2(delta[1], delta[0]))
            angle = (angle+90) % 180 - 90
            d.text(*(np.array([x, y])-.25*inward), f"{distance:.3f} Å",
                   rotation=angle, rotation_mode="anchor", ha="center", va="center",
                   color="#303F49", zorder=6,
                   bbox=dict(facecolor="white", edgecolor="none", pad=.25))
        color = colors.get(name.split()[0], "#303F49")
        d.text(cx, cy-1.82, name, ha="center", va="top", color=color,
               weight="bold", linespacing=.96)
        d.text(cx, cy-3.30, f"H-bond edges: {hydrogen_edge_count(q)}", ha="center",
               color=METHOD_COLORS["MobiPES"])
    for artist in (*d.lines, *d.collections):
        artist.set_clip_on(False)
    for footer in relaxation_fig.texts:
        footer.set_visible(False)
    relaxation_fig.text(.035, .968, "a", weight="bold", va="bottom")
    relaxation_fig.text(.059, .968, "Constrained local geometry relaxation",
                        weight="bold", va="bottom")
    endpoint_energy.remove()
    e.remove()
    energy_axis = relaxation_fig.add_axes([.537, .707, .396, .221])
    force_axis = energy_axis.twinx()
    force_axis.spines["right"].set_visible(True)
    force_axis.spines["left"].set_visible(False)
    force_axis.spines["bottom"].set_visible(False)
    relaxation_fig.text(.484, .968, "b", fontsize=11, weight="bold", va="bottom")
    relaxation_fig.text(.508, .968, "Endpoint reference energy and force",
                        fontsize=9.9, weight="bold", va="bottom")
    categories = np.arange(len(METHODS))
    series = (
        (energy_axis, "reference_energy", -.24, "o", "-", "Energy (left)"),
        (force_axis, "reference_force_rms", .24, "^", "--", "Force RMS (right)"),
    )
    from matplotlib.lines import Line2D
    legend = []
    for axis, field, offset, marker, linestyle, label in series:
        for _, group in opt.groupby("id", sort=False):
            values = group.set_index("method").loc[list(METHODS), field]
            axis.plot(categories+offset, values, color=PAIR_LINK_COLOR, lw=.55,
                      ls=linestyle, alpha=.65, zorder=1)
            for j, method in enumerate(METHODS):
                axis.scatter(j+offset, values[method], marker=marker,
                             color=colors[method], s=11, alpha=.8, zorder=2)
        for j, method in enumerate(METHODS):
            values = opt.loc[opt.method == method, field]
            lo, mid, hi = np.quantile(values, [.25, .5, .75])
            axis.errorbar(j+offset+.12, mid, yerr=[[mid-lo], [hi-mid]], fmt=marker,
                          markerfacecolor="white", markeredgewidth=1.1, ms=4.6,
                          color=colors[method], capsize=2.5, lw=1.3, zorder=3)
        legend.append(Line2D([], [], marker=marker, ls=linestyle, lw=.55, ms=4,
                             color=MUTED_INK, label=label))
    energy_axis.set(xlim=(-.58, 2.63), ylim=(-15.4, -4.75), yticks=(-14, -12, -10, -8, -6),
                    ylabel="Energy (kcal/mol)")
    force_axis.set(ylim=(.22, 2.12), yticks=(.5, 1, 1.5, 2),
                   ylabel="Force RMS (kcal/mol/Å)")
    for axis in (energy_axis, force_axis):
        axis.tick_params(labelsize=7)
        axis.yaxis.label.set_fontsize(7.3)
    labels = []
    for method in METHODS:
        subset = opt[opt.method == method]
        energy = subset.reference_energy.median()
        force = subset.reference_force_rms.median()
        labels.append(f"{method}\n{energy:.3f} / {force:.3f}\n{subset.bound_active.sum()}/12 active")
    energy_axis.set_xticks(categories, labels)
    energy_axis.grid(axis="y", color=GRID_COLOR, lw=.5)
    energy_axis.legend(handles=legend, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.445),
                       frameon=False, handlelength=1.2, columnspacing=.65)
    matrix_axes = [relaxation_fig.add_axes([x, .236, .126, .214])
                   for x in (.532, .674, .816)]
    bar_axes = relaxation_fig.add_axes([.961, .239, .010, .208])
    draw_transition_matrices(relaxation_fig, matrix_axes, bar_axes, matrices, colors)
    for ax in matrix_axes:
        ax.tick_params(labelsize=7, length=2.5)
    for ax in matrix_axes:
        ax.set_xlabel("")
    matrix_axes[0].set_ylabel("Initial edges", labelpad=2)
    for ax in matrix_axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
    relaxation_fig.text(.737, .169, "Endpoint edges", ha="center")
    relaxation_fig.text(.484, .507, "c", fontsize=11, weight="bold", va="bottom")
    relaxation_fig.text(.508, .507, "Hydrogen-bond edge transitions",
                        fontsize=9.9, weight="bold", va="bottom")
    for artist in relaxation_fig.findobj(Text):
        artist.set_fontsize(10.5)
    for suffix in ("pdf", "png", "svg"):
        relaxation_fig.savefig(OUT / f"figure6_combined.{suffix}", dpi=360,
                               bbox_inches="tight", pad_inches=.10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "objective-example", "plot"), nargs="?", default="run")
    parser.add_argument("--nve", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "run":
        structure(args.nve)
    elif args.stage == "objective-example":
        objective_example()
    else:
        plot()


if __name__ == "__main__":
    main()
