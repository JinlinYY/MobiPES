"""Convert the q-AQUA XYZ archive into the water-cluster arrays used by MobiPES."""
import argparse
import gzip
from pathlib import Path

import numpy as np

from .datasets import DATA_ROOT

OUTPUT = DATA_ROOT / 'Mobius_Multilevel' / 'q-AQUA'


def read_order(path, order):
    source_symbols = ['H'] * (2 * order) + ['O'] * order
    atom_indices = np.array([(2 * order + i, 2 * i, 2 * i + 1)
                             for i in range(order)], dtype=np.int32)
    coordinates, energies = [], []
    open_source = gzip.open if path.suffix == '.gz' else open
    with open_source(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            record = len(energies) + 1
            if int(line) != 3 * order:
                raise ValueError(f'{path}: incorrect atom count for record {record}')
            energies.append(float(stream.readline()))
            atoms = [stream.readline().split() for _ in source_symbols]
            if any(len(atom) != 4 or atom[0] != symbol for atom, symbol in zip(atoms, source_symbols)):
                raise ValueError(f'{path}: unexpected atom layout for record {record}')
            coordinates.append([[float(value) for value in atom[1:]] for atom in atoms])
    if not coordinates:
        raise ValueError(f'{path}: no records found')
    water = np.asarray(coordinates)[:, atom_indices]
    bonds = np.linalg.norm(water[:, :, :1] - water[:, :, 1:], axis=-1)
    atypical = ((bonds < 0.7) | (bonds > 1.5)).any(axis=(1, 2))
    return dict(
        source_row=np.arange(1, len(water) + 1, dtype=np.int32),
        water_xyz_angstrom=water,
        interaction_energy_hartree=np.asarray(energies),
        source_atom_indices=atom_indices,
        atypical_oh_geometry=atypical,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Directory containing the q-AQUA XYZ files or their gzip archives')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()

    orders = {}
    for order in (2, 3, 4):
        source = args.source / f'{order}b_data.xyz'
        if not source.is_file():
            source = source.with_suffix('.xyz.gz')
        orders[order] = read_order(source, order)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for order, data in orders.items():
        target = args.output_dir / f'order_{order}.npz'
        np.savez_compressed(target, **data)
        print(f'{target}: {(~data["atypical_oh_geometry"]).sum():,} of {len(data["source_row"]):,} records retained')


if __name__ == '__main__':
    main()
