# Datasets

Coordinates are in ångströms. Each molecule is represented internally in O, H, H order. q-AQUA and PhyNEO energies are converted from Hartree using 627.509474 kcal/mol per Hartree. mbGDML Water energies are supplied in kcal/mol. Obtain the datasets from their original repositories.

| Dataset | Label | Records used before overlap screening |
| --- | --- | --- |
| q-AQUA | CCSD(T) irreducible interaction energy | 70,120 dimers, 44,737 trimers, 3,692 tetramers |
| mbGDML Water | MP2/def2-TZVP irreducible interaction energy | 11,124 dimers, 5,000 trimers |
| PhyNEO Water | CCSD(T)/CBS total intermolecular energy | 3,833 dimers, 6,555 trimers, 6,761 tetramers |

## q-AQUA

Obtain `2b_data.xyz`, `3b_data.xyz`, and `4b_data.xyz` from the [q-AQUA repository](https://github.com/jmbowma/q-AQUA). Pass the directory containing those files to the converter.

```bash
python -m mobipes.data.prepare_qaqua path/to/extracted/q-AQUA
```

The converter preserves the order of records, arranges each water molecule in O, H, H order, and flags any configuration with an assigned intramolecular O–H distance outside 0.7–1.5 Å. Training filters out the flagged geometries. The arrays are written to `dataset/Mobius_Multilevel/q-AQUA/order_2.npz`, `order_3.npz`, and `order_4.npz`. Each array preserves the source row, coordinates, reference energy, atom mapping, and geometry flag. [q-AQUA paper](https://doi.org/10.1021/acs.jpclett.2c00966).

## mbGDML Water

Place the two water files from the [mbGDML dataset repository](https://github.com/keithgroup/mbgdml-h2o-meoh-mecn) in `dataset/mbGDML/`.

```text
140h2o.sphere.gfn2.md.500k.prod1.3h2o.cm10.dset.2h2o-dset.mb-cm6.npz
140h2o.sphere.gfn2.md.500k.prod1.3h2o-dset.mb-cm10.npz
```

The loader uses `R` for coordinates, `E` for energies, and `F` for forces. The parent-frame key is stored in the first two columns of `r_prov_specs`. MobiPES uses energy supervision. The official GDML reference also uses forces. [mbGDML paper](https://doi.org/10.1039/D3DD00011G).

## PhyNEO Water

Copy the `ccsdt_data` directory from the [PhyNEO Water repository](https://github.com/plumbum082/water_force_field) into `dataset/PhyNEO/`. The `dimer`, `trimer`, and `tetramer` subdirectories must each contain `coord.npy` and `ene_inter`. The `ene_inter` values are total interaction energies relative to isolated monomers. Additional cluster sizes can be evaluated by including the corresponding `pentamer` and `octamer` folders. [PhyNEO Water paper](https://doi.org/10.1021/jacs.4c07099).
