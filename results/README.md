# Reference results

These files provide per-seed metrics and split counts for the water-cluster experiments. Energies and energy errors are in kcal/mol. Files named `*_audit.csv` record sample counts after overlap screening.

## Benchmark summary

[`benchmark_summary.csv`](benchmark_summary.csv) contains one row per dataset, task, split, model, and label budget. Each metric has separate columns for the mean and sample standard deviation across five seeds. The label budget is a percentage, so `1` denotes 1%.

The q-AQUA `4B-only` rows contain the target-order baselines shared by the 2B-to-4B and 3B-to-4B comparisons. For mbGDML Water, `3B-only` refers to adaptation on mbGDML trimer labels using a q-AQUA dimer initialization.

## Per-seed results

| Task | Reference CSV |
| --- | --- |
| q-AQUA 2B → 3B | [Test metrics](q_aqua_final_tuned.csv) and [validation candidates](q_aqua_final_tuning_validation.csv) |
| q-AQUA 2B → 4B | [Test metrics](q_aqua_two_to_four.csv) and [split audit](q_aqua_two_to_four_audit.csv) |
| q-AQUA 3B → 4B | [Test metrics](q_aqua_fourbody_transfer.csv) and [split audit](q_aqua_fourbody_transfer_audit.csv) |
| mbGDML Water 2B → 3B | [Test metrics](mbgdml_water_two_to_three.csv) |
| PhyNEO Water 2B → 3-mer and 2B → 4-mer | [Test metrics by cluster size](phyneo_water_dimer_to_cluster.csv) |

`q_aqua_final_model_factorial_summary.csv` reports the eight combinations of physical components. `water_target_*.csv` and `q_aqua_geometry_*.csv` contain baseline and holdout comparisons. In filenames, `q3` and `q4` identify the two q-AQUA target orders, while `mb` identifies the mbGDML Water parent-frame task. The [reproduction guide](../docs/reproduction.md) gives the run commands and supervision details.

## Dimer encoder

[`q_aqua_ablation_101_pretrain.pt`](q_aqua_ablation_101_pretrain.pt) contains the seed-101 q-AQUA dimer encoder and its dimer readout and polarization state dictionaries. Higher-order workflows load the `backbone` state dictionary and freeze it. The checkpoint was selected by dimer validation MAE before higher-order adaptation.

SHA-256 `88a9cfa234963acdccf1b3cd4e11e77dc32c527a14c310f74771b6dd36424308`.

## Figure reproduction

`figure_reproduction/` stores inputs and outputs for reproducing manuscript Figures 3 and 4. The rotation reference tabulates the fitted three-body energy at zero displacement. [Reference curve](figure_reproduction/official_reference_curve.csv) · [q-AQUA potential](https://github.com/jmbowma/q-AQUA).

[Structure exploration](structure_exploration/) contains held-out screening predictions, ranking metrics, and paired relaxation trajectories and endpoints for Figures 5 and 6. See the [column and unit guide](../docs/structure_exploration.md).
