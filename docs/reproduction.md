# Reproducing the MobiPES experiments

Run all commands from the repository root. Prepare the [datasets](datasets.md) and use the seed-101 dimer checkpoint in [`results/`](../results/README.md). The main experiment scripts write per-seed CSVs to that directory. Use a separate checkout for a rerun if you want to keep the supplied reference CSVs beside the new outputs.

To retrain the dimer encoder from the full q-AQUA split, run the command below. It writes `results/q_aqua_ablation_101_pretrain.pt`, the checkpoint used by the higher-order scripts. The dimer stage selects its best epoch by validation MAE.

```bash
python -m mobipes.experiments.pretrain_dimers --dataset q-aqua --device cuda --dimer-only --seeds 101 --epochs 100 --patience 20 --output results/q_aqua_ablation.csv
```

## Six transfer tasks

| Dataset and task | Target | Command |
| --- | --- | --- |
| q-AQUA 2B → 3B | Irreducible three-body energy | `python -m mobipes.experiments.q_aqua_trimer` |
| q-AQUA 2B → 4B | Irreducible four-body energy | `python -m mobipes.experiments.q_aqua_tetramer --direct` |
| q-AQUA 3B → 4B | Irreducible four-body energy | `python -m mobipes.experiments.q_aqua_tetramer` |
| mbGDML Water 2B → 3B | Irreducible three-body energy | `python -m mobipes.experiments.mbgdml_transfer` |
| PhyNEO Water 2B → 3-mer | Total trimer interaction energy | `python -m mobipes.experiments.phyneo_transfer --orders 3 4` |
| PhyNEO Water 2B → 4-mer | Total tetramer interaction energy | Same PhyNEO command, select `order=4` in the output |

The five evaluation seeds are 101–105. The split targets are 70% fitting, 15% validation, and 15% test before overlap screening. For each seed, the target-order budget is the selected percentage of the cleaned fitting-pool size, rounded to the nearest integer. The percentages are 1, 5, 10, 20, 40, 60, 80, and 100. About one-fifth of the budget is allocated to validation, subject to pool capacity. The 100% setting therefore includes a validation allocation. Lower-order labels are recorded separately. Report MAE and RMSE in kcal/mol and R² on the held-out test split, with means and sample standard deviations across seeds.

- **q-AQUA.** Sorted interatomic distances quantized at 0.0001 Å define hash groups. Screening uses the unquantized signature with an L∞ tolerance of 0.001 Å. Target validation and test clusters are screened against dimer subsets used for fitting or selecting the frozen encoder. The 3B → 4B task also removes trimer fitting and validation records that are similar to subclusters of held-out tetramers.
- **mbGDML Water.** Dimers and trimers from the same parent frame share a split. A two-body adapter is fitted before the target-order readout.
- **PhyNEO Water.** Each target cluster size is split independently by geometry. Held-out dimer subsets screen the dimer adaptation pool. The trimer and tetramer readouts are trained separately.

For the full q-AQUA trimer model, each seed and budget selects the lowest validation MSE among three `(inner cutoff, outer cutoff, learning rate)` settings. These are `(5 Å, 9 Å, 0.001)`, `(8 Å, 12 Å, 0.001)`, and `(8 Å, 12 Å, 0.0006)`.

## Component ablation

The following commands produce the eight combinations of polarization-state features, fixed polarization prior, and dissociation envelope. The factorial summary checks that the variants share fitting, validation, test, and readout parameter counts.

```bash
python -m mobipes.experiments.q_aqua_mobiresponse
python -m mobipes.experiments.q_aqua_mobiresponse --percentages 100 --output-suffix _full
python -m mobipes.experiments.q_aqua_mobiresponse --state-only-control --percentages 1 5 10 100 --output-suffix _state_only
python -m mobipes.experiments.q_aqua_mobiresponse --feature-ablation --percentages 1 5 10 100 --output-suffix _feature_ablation
python -m mobipes.experiments.q_aqua_mobiresponse --final-ablation --percentages 20 40 60 80 --output-suffix _final_ablation_extra
python -m mobipes.experiments.q_aqua_mobiresponse --factorial-complement --percentages 1 5 10 20 40 60 80 100 --output-suffix _factorial_complement
python -m mobipes.analysis.q_aqua_final_factorial
```

## Molecular learning baselines

Use `python -m mobipes.baselines.water_target_baselines MODEL --task TASK` for XGBoost, PIP, PaiNN, frozen MACE-OFF23 small, or NequIP. Replace `MODEL` with `XGBoost`, `PIP`, `PaiNN`, `MACE_OFF23_last`, or `NequIP`, and use `q3` for q-AQUA 3B, `q4` for q-AQUA 4B, or `mb` for mbGDML Water 3B. Table 2 compares the 1%, 5%, 20%, and 40% subsets.

- **EquiformerV2 with a frozen q-AQUA dimer encoder.** Use `python -m mobipes.experiments.q_aqua_ablation_five` for the 1%, 5%, 10%, and 100% three-body budgets and `python -m mobipes.baselines.q_aqua_factorial_baselines` for 20%, 40%, 60%, and 80%.
- **EquiformerV2 trained with target-order labels.** Run `python -m mobipes.baselines.q_aqua_target_order_only --orders 3 --last-block --output results/q_aqua_target_order_last_block.csv` to train the last interaction block and readout on 3B. Run `python -m mobipes.baselines.q_aqua_target_order_only --orders 4` to train the full encoder and readout on 4B. These commands initialize the encoder randomly and resume completed rows from the output CSV.
- **Official GDML.** Run `python -m mobipes.baselines.mbgdml_official_baseline` for the force-supervised three-body reference on the mbGDML parent-frame split. Move the supplied `water_target_mb_GDML_energy_forces.csv` aside for a fresh run. The runner resumes completed seed/budget pairs from this CSV.

## Geometry holdouts

The q-AQUA shift tests use the 85th percentile of maximum O–O separation, negative minimum O–O separation, or the range of the three O–O distances. These scores define the stretched, close-contact, and distance-imbalanced test sets, respectively. The fitting and validation pools are screened against test signatures at a tolerance of 0.05 Å and against each other at 0.001 Å.

```bash
python -m mobipes.experiments.q_aqua_geometry_dissociation
python -m mobipes.experiments.q_aqua_additional_geometry_splits
python -m mobipes.experiments.q_aqua_additional_geometry_splits --middle
python -m mobipes.experiments.q_aqua_geometry_direct
```

The first three commands produce the matched splits and PIP comparisons. Use `python -m mobipes.baselines.q_aqua_geometry_baselines MODEL` with `XGBoost`, `PaiNN`, `MACE_OFF23_last`, or `NequIP` for the additional baselines. This command verifies split counts against the generated PIP runs and resumes from the corresponding baseline CSV if it exists.

## Polarization analysis and representative trimer

```bash
python -m mobipes.analysis.q_aqua_paper_figures
```

This retrains the seed-101 q-AQUA trimer readout with the 10% budget and 5–9 Å envelope. It writes the regenerated Figures 3 and 4, polarization-state statistics, dissociation energies and projected path forces, and the representative rotation and separation scans to `results/figure_reproduction/`. The manuscript figures are available in [`figures/`](../figures). The included rotation reference comes from the q-AQUA fitted potential for filtered trimer index 21319. The independent CCSD(T) label applies to the original configuration at zero rotation and displacement.

## Structure exploration

[Screening and local relaxation](structure_exploration.md) describes the protocols, commands and reference potential for Figures 5 and 6.
