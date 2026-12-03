# MobiPES

MobiPES predicts the irreducible three-body interaction energy of a water trimer from its atomic coordinates. It combines features from a pretrained EquiformerV2 encoder with pairwise atomic-distance descriptors and polarization-state features. The polarization-state features describe the local electric fields and induced dipoles at the oxygen sites.

A self-consistent induced-dipole model calculates polarization energies for the trimer and its molecular subsets. Möbius decomposition isolates the irreducible three-body polarization contribution $\Delta_3 P$. A neural network $f_\theta$ learns the remaining short-range interactions from the combined molecular features $\mathbf{z}$. The smooth dissociation envelope $C_3$ makes this correction vanish when the molecular interaction graph disconnects.

$$
\widehat{E}_{\mathrm{3B}}(\mathbf{R}) = \Delta_3 P(\mathbf{R}) + C_3(\mathbf{R}) f_\theta(\mathbf{z}(\mathbf{R})).
$$

[Figure 1. MobiPES framework](figures/figure_1_framework.png)

## Getting started

1. [Install the Python and CUDA dependencies.](docs/installation.md)
2. [Download and prepare the datasets.](docs/datasets.md)
3. [Run the transfer tasks, baselines, or physical analyses.](docs/reproduction.md)

After preparing q-AQUA, run one trimer experiment with seed 101 and a 1% target label budget from the repository root.

```bash
python -m mobipes.experiments.q_aqua_trimer --seeds 101 --percentages 1 --output-dir results/quickstart
```

The first CSV in `results/quickstart`, `q_aqua_final_tuned.csv`, records the validation-selected model and its test MAE, RMSE, and R². The second, `q_aqua_final_tuning_validation.csv`, records all three hyperparameter candidates. The 1% budget includes both fitting and validation labels.

Run the polarization tests with `python -m unittest discover -s tests -v`.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/mobipes/`](src/mobipes) | MobiPES model, polarization solver, encoder, and molecular features |
| [`src/mobipes/data/`](src/mobipes/data) | Data loading, q-AQUA conversion, and evaluation splits |
| [`src/mobipes/experiments/`](src/mobipes/experiments) | Dimer pretraining, many-body transfer, and model ablations |
| [`src/mobipes/baselines/`](src/mobipes/baselines) | Reference model training and evaluation |
| [`src/mobipes/analysis/`](src/mobipes/analysis) | Figure generation and metric summaries |
| [`figures/`](figures) | Manuscript Figures 1–4 |
| [`results/vpm/`](results/vpm/README.md) | Benchmark summary, per-seed results, split audits, and dimer checkpoint |
| [`tests/`](tests) | Polarization, symmetry, force, and dissociation tests |

The [model formulation](docs/method.md) maps the equations to their implementation.

## Citation

Please cite *Möbius-Resolved Polarization for Many-Body Potential Energy Surfaces* by Jinlin Ye, Hang Yuan, Hongchang Zhang, Zhizheng Xu, Xin Yang, Minghao Sun, Shuohan Wang, Yang Li, Yu Wang, Lang Jiang, Xinchen Kang, and Wei Zhang. Please also cite the original sources for the datasets used in your work.
