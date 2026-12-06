"""Audit Figure 5 and 6 against original observations and the q-AQUA potential."""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from mobipes.analysis.constrained_relaxation import (
    METHODS, OUT, clearance, hydrogen_edge_count, reference,
)
from mobipes.data.datasets import load


def main():
    predictions = pd.read_csv(OUT / "screening_predictions.csv")
    metrics = pd.read_csv(OUT / "screening_metrics.csv")
    assert set(metrics.order) == {3, 4} and set(metrics.seed) == set(range(101, 106))
    assert set(predictions.budget) == {5}
    assert not metrics.duplicated(["order", "seed", "method", "fraction"]).any()
    assert set(metrics.fraction) == {.01, .025, .05, .1, .2, .3}
    for (order, seed), pool in predictions.groupby(["order", "seed"]):
        assert pool.groupby("method").id.apply(tuple).nunique() == 1
        assert pool.groupby("method").reference.apply(tuple).nunique() == 1
        for method, group in pool.groupby("method"):
            ref, pred = group[["reference", "prediction"]].to_numpy().T
            low = np.argsort(ref, kind="stable")[:int(np.ceil(.05*len(ref)))]
            values = metrics[(metrics.order == order) & (metrics.seed == seed) &
                             (metrics.method == method)]
            assert len(values) == 6
            for row in values.itertuples():
                selected = np.argsort(pred, kind="stable")[:int(np.ceil(row.fraction*len(ref)))]
                np.testing.assert_allclose(
                    [row.recall, row.spearman, row.kendall, row.low_energy_mae],
                    [np.intersect1d(low, selected).size/len(low), spearmanr(ref, pred).statistic,
                     kendalltau(ref, pred).statistic, np.abs(ref[low].astype(np.float32)-pred[low].astype(np.float32)).mean()],
                    rtol=3e-7, atol=1e-10)
    summary = metrics.groupby(["order", "method", "fraction"])[
        ["recall", "spearman", "kendall", "low_energy_mae"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(OUT / "figure5_summary.csv")

    opt = pd.read_csv(OUT / "optimization.csv")
    coords = np.load(OUT / "optimized_coordinates.npy")
    starts = load("q-aqua", 3)[0][opt.id.to_numpy()].astype(np.float32).astype(float)
    assert len(opt) == len(coords) == 36 and opt.id.nunique() == 12
    assert all(tuple(group.method) == METHODS for _, group in opt.groupby("id"))
    assert np.max(np.abs(coords-starts)) <= .12+1e-6
    margins = np.array([clearance(x.ravel()).min() for x in coords])
    assert margins.min() >= -1e-5
    hits = (np.abs(coords-starts).max(axis=(1, 2, 3)) >= .12-1e-6) | (margins < 1e-5)
    np.testing.assert_array_equal(hits, opt.bound_active)
    dx = np.eye(27)*1e-4
    recomputed = []
    for q in coords.reshape(-1, 27):
        energy, _ = reference(np.vstack([q, q+dx, q-dx]))
        force = (energy[1:28]-energy[28:])/(2e-4)
        recomputed.append((energy[0], np.sqrt(np.mean(force**2))))
    residuals = np.abs(np.array(recomputed)-opt[["reference_energy", "reference_force_rms"]].to_numpy())
    assert residuals.max() < 1e-7
    initial, _ = reference(starts.reshape(-1, 27))
    np.testing.assert_allclose(initial, opt.initial_reference, rtol=0, atol=1e-7)
    edges = opt[["id", "method"]].copy()
    edges["initial_edges"] = [hydrogen_edge_count(q) for q in starts]
    edges["endpoint_edges"] = [hydrogen_edge_count(q) for q in coords]
    edges["delta_edges"] = edges.endpoint_edges - edges.initial_edges
    edges.to_csv(OUT / "figure6_hydrogen_bonds.csv", index=False)
    print("Verified observations:", len(predictions), "predictions,", len(metrics), "metric rows")
    print("Max endpoint recomputation residuals:", residuals.max(axis=0))
    focal = summary.xs(.05, level="fraction").recall_mean.unstack()
    print(focal[["MobiPES", "Pairwise + polarization"]])
    print("Gains (pp):", 100*(focal["MobiPES"]-focal["Pairwise + polarization"]))
    print(pd.crosstab(edges.method, np.sign(edges.delta_edges)).to_string())
    print(opt.groupby("method")[["reference_energy", "reference_force_rms", "bound_active"]].agg(
        {"reference_energy": "median", "reference_force_rms": "median", "bound_active": "sum"}))
    k = np.flatnonzero((opt.id == 3211) & (opt.method == "MobiPES"))[0]
    left, right = np.triu_indices(3, 1)
    for x in (starts[k], coords[k]):
        print("ID 3211 O–O:", np.linalg.norm(x[left, 0]-x[right, 0], axis=-1))


if __name__ == "__main__":
    main()

