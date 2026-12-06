# Structure exploration

## Low-energy configuration screening (Figure 5)

Rank held-out PhyNEO Water trimers and tetramers by predicted full-cluster energy. Each of five splits (seeds 101–105) uses a 5% target-label budget including validation. All four methods rank the same candidates within each split. Recall measures the fraction of the reference lowest-energy 5% recovered at each review budget. Both set sizes are rounded up.

Run from the repository root in the environment described in [Installation](installation.md).

```bash
python -m mobipes.analysis.low_energy_screening
```

In `results/structure_exploration/`, `screening_predictions.csv` records the cluster size, split seed, method, configuration ID, and predicted and reference energies (kcal/mol). In `screening_metrics.csv`, `fraction` is the reviewed share of the test pool. Recall varies with this fraction. Spearman and Kendall correlations use the full pool, and low-energy MAE uses the reference lowest-energy set.

## Constrained local geometry relaxation (Figure 6)

Twelve held-out seed-101 q-AQUA trimers share the same starting coordinates across three objectives: pairwise, MobiPES and full q-AQUA. SLSQP limits each Cartesian displacement to 0.12 Å and enforces minimum atom-pair distances. Full q-AQUA evaluates all endpoints. Reported endpoint forces can be nonzero at active constraints.

To rerun the optimization, build the [q-AQUA v1 potential](https://github.com/jmbowma/q-AQUA) with its coefficient directory intact. Copy the supplied [scan3 driver](../src/mobipes/analysis/scan3.f90) into its Fortran source directory. With GNU Fortran and the upstream Makefile, run the following in that directory from a clean source tree:

```bash
make FC=gfortran FFLAGS="-O2 -fdefault-real-8 -fdefault-double-8" getpot.x
gfortran -O2 -fdefault-real-8 -fdefault-double-8 -o scan3 scan3.f90 constants.o pot_monomer_mod.o pot_monomer.o ltp2011_chg.o ltp2011_dms.o bemsa2b_v8.o bemsa3b_v1.o bemsa3b_v9.o bemsa4b_v3.o pes_shell.o
export MOBIPES_QAQUA_SCAN="$PWD/scan3"
```

On Windows, set the same environment variable to the absolute executable path and make the compiler runtime available on PATH. From the MobiPES repository root, run:

```bash
python -m mobipes.analysis.constrained_relaxation
python -m mobipes.analysis.constrained_relaxation objective-example
python -m mobipes.analysis.audit_structure_figures
```

In `optimization.csv`, each row represents one starting configuration and one method. Energies are in kcal/mol and force RMS is in kcal/mol/Å. The corresponding row of `optimized_coordinates.npy` stores the nine endpoint Cartesian coordinates in Å. The trajectory and example tables record iteration-level results; `reference_forces.csv` records initial force errors.

## Reproducing the figures

Run each plotting command from the repository root to regenerate its figure from the supplied results.

| Figure | Plotting command | Published files |
| --- | --- | --- |
| 5. Low-energy configuration screening | `python -m mobipes.analysis.low_energy_screening plot` | [PNG](../figures/figure_5_low_energy_screening.png) · [SVG](../figures/figure_5_low_energy_screening.svg) · [PDF](../figures/figure_5_low_energy_screening.pdf) |
| 6. Constrained local geometry relaxation | `python -m mobipes.analysis.constrained_relaxation plot` | [PNG](../figures/figure_6_local_relaxation.png) · [SVG](../figures/figure_6_local_relaxation.svg) · [PDF](../figures/figure_6_local_relaxation.pdf) |
