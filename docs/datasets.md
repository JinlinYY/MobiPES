# Datasets

The three water datasets are bundled in [`dataset/`](../dataset) and can be loaded from the repository root. Coordinates are in ångströms. Each molecule is represented internally in O, H, H order. q-AQUA and PhyNEO energies are converted from Hartree using 627.509474 kcal/mol per Hartree. mbGDML Water energies are supplied in kcal/mol.

| Dataset | Label | Records used before overlap screening |
| --- | --- | --- |
| q-AQUA | CCSD(T) irreducible interaction energy | 70,120 dimers, 44,737 trimers, 3,692 tetramers |
| mbGDML Water | MP2/def2-TZVP irreducible interaction energy | 11,124 dimers, 5,000 trimers |
| PhyNEO Water | CCSD(T)/CBS total intermolecular energy | 3,833 dimers, 6,555 trimers, 6,761 tetramers |

## q-AQUA

The experiments read the prepared dimer, trimer, and tetramer arrays in [`dataset/Mobius_Multilevel/q-AQUA/`](../dataset/Mobius_Multilevel/q-AQUA). The original XYZ files are stored with gzip compression in [`dataset/q-AQUA/`](../dataset/q-AQUA). To rebuild the arrays, run the converter from the repository root.

```bash
python -m mobipes.data.prepare_qaqua dataset/q-AQUA
```

The converter preserves the order of records, arranges each water molecule in O, H, H order, and flags any configuration with an assigned intramolecular O–H distance outside 0.7–1.5 Å. Training filters out the flagged geometries. Each generated array preserves the source row, coordinates, reference energy, atom mapping, and geometry flag. [q-AQUA source revision](https://github.com/jmbowma/q-AQUA/tree/91c90d264eee1a7ba9b5de36f6dd7228c0080a02) · [MIT license](../dataset/q-AQUA/LICENSE) · [q-AQUA paper](https://doi.org/10.1021/acs.jpclett.2c00966)

## mbGDML Water

The water NPZ files from the 140-water trajectory are bundled in [`dataset/mbGDML/`](../dataset/mbGDML). The benchmark uses the dimer and trimer files below.

```text
140h2o.sphere.gfn2.md.500k.prod1.3h2o.cm10.dset.2h2o-dset.mb-cm6.npz
140h2o.sphere.gfn2.md.500k.prod1.3h2o-dset.mb-cm10.npz
```

The loader uses `R` for coordinates, `E` for energies, and `F` for forces. The parent-frame key is stored in the first two columns of `r_prov_specs`. MobiPES uses energy supervision. The official GDML reference also uses forces. [mbGDML dataset source](https://github.com/keithgroup/mbgdml-h2o-meoh-mecn) · [CC BY 4.0 license](../dataset/mbGDML/LICENSE) · [mbGDML paper](https://doi.org/10.1039/D3DD00011G)

## PhyNEO Water

The [`dataset/PhyNEO/ccsdt_data/`](../dataset/PhyNEO/ccsdt_data) directory includes coordinates (`coord.npy`) and total interaction energies relative to isolated monomers (`ene_inter`) for dimers, trimers, tetramers, pentamers, and octamers. The manuscript transfer tasks use dimers, trimers, and tetramers. [PhyNEO Water dataset source](https://github.com/plumbum082/water_force_field/tree/main/ccsdt_data) · [GPL-3.0 license](../dataset/PhyNEO/LICENSE) · [PhyNEO Water paper](https://doi.org/10.1021/jacs.4c07099)
