"""Water-cluster coordinates, reference energies, and parent-frame data."""
from pathlib import Path

import numpy as np

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = _PACKAGE_ROOT.parent / "dataset" if _PACKAGE_ROOT.name == "src" else Path("dataset")
HARTREE = 627.509474


def mbgdml_water(order):
    suffix = {2: '*2h2o-dset.mb-cm6.npz', 3: '*3h2o-dset.mb-cm10.npz'}[order]
    file, = (DATA_ROOT / 'mbGDML').glob(suffix)
    with np.load(file) as data:
        if (str(data['e_unit']), str(data['r_unit'])) != ('kcal/mol', 'Angstrom'):
            raise ValueError('Unexpected mbGDML units')
        if not np.array_equal(data['z'], np.tile([8, 1, 1], order)):
            raise ValueError('Unexpected mbGDML atom ordering')
        return (data['R'].reshape(-1, order, 3, 3), data['E'],
                data['F'].reshape(-1, order, 3, 3), data['r_prov_specs'][:, :2])


def load(dataset, order):
    if dataset == 'q-aqua':
        file = DATA_ROOT / 'Mobius_Multilevel/q-AQUA' / f'order_{order}.npz'
        with np.load(file) as data:
            keep = ~data['atypical_oh_geometry']
            return data['water_xyz_angstrom'][keep], HARTREE * data['interaction_energy_hartree'][keep]
    name = {2: 'dimer', 3: 'trimer', 4: 'tetramer', 5: 'pentamer', 8: 'octamer'}[order]
    folder = DATA_ROOT / 'PhyNEO/ccsdt_data' / name
    positions = np.load(folder / 'coord.npy').reshape(-1, order, 3, 3)
    return positions, HARTREE * np.loadtxt(folder / 'ene_inter').reshape(-1)
