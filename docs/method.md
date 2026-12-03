# Model formulation

For a water cluster S, MobiPES solves a linear induced-dipole system independently on each molecular subset T, keeping the subset at its coordinates in S. The positive-definite polarization matrix ensures a unique minimum of the quadratic polarization energy. Möbius inversion combines the subset energies with alternating signs and isolates the irreducible polarization contribution at the order of S.

The MobiPES prediction for an irreducible energy adds a neural correction to this fixed polarization contribution. The correction is multiplied by a smooth dissociation envelope built from the mean product of oxygen–oxygen edge weights over all spanning trees. The correction and its derivative vanish when the molecular graph disconnects at the outer cutoff. The polarization term decays with intermolecular separation.

## Readout and transfer

- The q-AQUA trimer readout combines 32 scalar EquiformerV2 features, 36 permutation-canonical atom-pair distances, and 15 pooled polarization-state features. The state features summarize oxygen-site fields and induced dipoles through five scalar invariants with mean, maximum, and minimum pooling. The MLP widths are 83–256–256–128–1 with SiLU activations.
- q-AQUA four-body experiments replace the 36 distances with 55 rank-sampled distances to share an input shape across trimers and tetramers. The direct path initializes the four-body MLP from scratch after dimer-encoder pretraining. The transfer path initializes it from an MLP trained on screened three-body data. Both paths use four-body fitting and validation labels.
- mbGDML Water trains an adapter on dimer energies, then freezes it for three-body readout fitting. Both the dimer and trimer stages use the parent-frame split.
- PhyNEO Water fits a dimer adapter and sums pair predictions as a baseline. The full model adds the cluster polarization energy minus the sum of pair polarization energies, then adds a gated cluster-size-specific correction. The full-cluster energy target includes all interaction orders present in the cluster.

## Code

| Component | Module |
| --- | --- |
| MobiPES readout, polarization-state features, and energy prediction | [`model.py`](../src/mobipes/model.py) |
| Induced-dipole solve, Möbius inversion, and dissociation envelope | [`polarization.py`](../src/mobipes/polarization.py) |
| EquiformerV2 backbone and scalar pooling | [`encoder.py`](../src/mobipes/encoder.py) |
| Canonical trimer distances and size-independent distance features | [`features.py`](../src/mobipes/features.py) |
| Geometry grouping and overlap screening | [`data/splits.py`](../src/mobipes/data/splits.py) |
| Trimer and tetramer readout training | [`experiments/q_aqua_trimer.py`](../src/mobipes/experiments/q_aqua_trimer.py), [`experiments/q_aqua_tetramer.py`](../src/mobipes/experiments/q_aqua_tetramer.py) |
| Differentiation along the trimer dissociation path | [`analysis/q_aqua_paper_figures.py`](../src/mobipes/analysis/q_aqua_paper_figures.py) |

The Supporting Information, Sections S1.1–S1.7, gives the equations, parameter definitions, and force calculation.
