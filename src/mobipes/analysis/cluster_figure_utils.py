"""Water-cluster drawing conventions for Figures 5 and 6."""
from pathlib import Path

import numpy as np

OUT = Path("results/structure_exploration")

# Shared palette for the screening and relaxation figures.
METHOD_COLORS = {
    "MobiPES": "#006BA6",
    "Pairwise": "#454F59",
    "Pairwise + polarization": "#A95314",
    "Direct EquiformerV2 readout": "#007A65",
    "q-AQUA": "#744789",
}
METHOD_STYLES = {
    "MobiPES": ("o", "-"),
    "Pairwise": ("s", "--"),
    "Pairwise + polarization": ("D", "-."),
    "Direct EquiformerV2 readout": ("^", ":"),
}
OXYGEN_COLOR = "#C84C39"
COVALENT_COLOR = "#7B858F"
HYDROGEN_BOND_COLOR = "#5795B5"
GRID_COLOR = "#E5E9ED"
PAIR_LINK_COLOR = "#9BA8B2"
MUTED_INK = "#4F5964"
WORKFLOW_NEUTRAL = "#F2F4F6"
MODEL_WASH = "#E9F3F9"


def hydrogen_edges(x):
    """Return donor-H/acceptor pairs with H···O ≤ 2.5 Å and D–H···A ≥ 150°."""
    edges = []
    for donor in range(len(x)):
        for acceptor in range(len(x)):
            if donor == acceptor:
                continue
            for h in (1, 2):
                dh = x[donor, h] - x[donor, 0]
                ha = x[acceptor, 0] - x[donor, h]
                distance = np.linalg.norm(ha)
                if distance <= 2.5 and dh @ ha >= .8660254 * np.linalg.norm(dh) * distance:
                    edges.append((donor, h, acceptor))
    return edges


def draw_cluster(ax, coordinates, center, scale, basis, origin=None):
    if origin is None:
        origin = coordinates[:, 0].mean(0)
    xy = ((coordinates - origin) @ basis)[..., :2] * scale + center
    for donor, h, acceptor in hydrogen_edges(coordinates):
        ax.plot(*np.stack((xy[donor, h], xy[acceptor, 0])).T,
                color=HYDROGEN_BOND_COLOR, lw=.8, ls=(0, (2, 2)), zorder=1)
    for water in xy:
        for hydrogen in water[1:]:
            ax.plot(*np.stack((water[0], hydrogen)).T, color=COVALENT_COLOR, lw=1.2, zorder=2)
    ax.scatter(*xy[:, 1:].reshape(-1, 2).T, s=11, facecolor="white",
               edgecolor=COVALENT_COLOR, linewidth=.55, zorder=3)
    ax.scatter(*xy[:, 0].T, s=23, color=OXYGEN_COLOR, edgecolor="white", linewidth=.45, zorder=4)
    return xy


def projection(coordinates):
    oxygen = coordinates[:, 0]
    _, _, axes = np.linalg.svd(oxygen - oxygen.mean(0), full_matrices=True)
    return axes.T
