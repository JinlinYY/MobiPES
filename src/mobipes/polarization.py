"""Variational polarization and fixed-basis many-body adaptation."""
from itertools import combinations

import torch
from torch import nn

COULOMB_KCAL_ANGSTROM = 332.06371


def mobius(function, order):
    """Evaluate every nonempty subset in the geometry of its parent cluster."""
    return sum((-1) ** (order - size) * function(subset)
               for size in range(1, order + 1)
               for subset in combinations(range(order), size))


class Polarization(nn.Module):
    """Isotropic oxygen-site induced dipoles driven by neutral water charges."""

    def __init__(self, energy_scale=1.):
        super().__init__()
        self.energy_scale = energy_scale
        self.response = nn.Parameter(torch.zeros(()))
        self.charge = nn.Parameter(torch.tensor(-0.4))
        self.damping = nn.Parameter(torch.zeros(()))

    def inverse_response(self, x):
        return 0.5 + torch.nn.functional.softplus(self.response)

    def forward(self, x):
        field, induced = self.state(x)
        return -0.5 * self.energy_scale * (field * induced).sum((1, 2))

    def state(self, x):
        """Permanent field and self-consistent induced dipoles at oxygen sites."""
        batch, order = x.shape[:2]
        oxygen = x[:, :, 0]
        eye = torch.eye(3, dtype=x.dtype, device=x.device)
        inter = ~torch.eye(order, dtype=torch.bool, device=x.device)
        damping = 0.7 + self.damping.sigmoid()
        r = oxygen[:, :, None] - oxygen[:, None, :]
        r2 = r.square().sum(-1) + damping.square()
        coupling = (3 * r[..., :, None] * r[..., None, :] / r2[..., None, None] - eye)
        coupling = coupling * (inter * r2.pow(-1.5))[..., None, None]
        # Submultiplicative block norm bound guarantees uniform diagonal dominance.
        bound = (2 * inter * r2.pow(-1.5)).sum(-1)
        diagonal = self.inverse_response(x)
        matrix = -coupling + torch.diag_embed(diagonal + bound)[..., None, None] * eye
        matrix = matrix.transpose(2, 3).reshape(batch, order * 3, order * 3)
        displacement = oxygen[:, :, None, None] - x[:, None]
        inv_r3 = (displacement.square().sum(-1) + damping.square()).pow(-1.5)
        charge = self.charge * x.new_tensor([2., -1., -1.])
        field = (displacement * (inv_r3 * inter[..., None] * charge)[..., None]).sum((2, 3))
        field = field.reshape(batch, order * 3, 1)
        induced = torch.linalg.solve(matrix, field)
        return field.reshape(batch, order, 3), induced.reshape(batch, order, 3)


class GeometryPolarization(Polarization):
    """Learn positive bounded inverse polarizability from each monomer geometry."""

    def __init__(self):
        super().__init__(COULOMB_KCAL_ANGSTROM)
        self.local = nn.Linear(2, 1, dtype=torch.float64)
        nn.init.zeros_(self.local.weight)
        nn.init.zeros_(self.local.bias)
        self.requires_grad_(False)
        self.local.requires_grad_(True)
        self.damping.requires_grad_(True)
        with torch.no_grad():
            self.charge.fill_(-.417)

    def inverse_response(self, x):
        bonds = x[:, :, 1:] - x[:, :, :1]
        length = bonds.norm(dim=-1)
        cosine = (bonds[:, :, 0]*bonds[:, :, 1]).sum(-1)/length.prod(-1).clamp_min(1e-8)
        geometry = torch.stack((length.mean(-1)-.96, cosine+.25), dim=-1)*5
        return 1/(.9+1.1*self.local(geometry).squeeze(-1).sigmoid())


def envelope(x, inner=5., outer=9.):
    """Smooth connectedness of the fragment graph via a sum over spanning trees."""
    order = x.shape[1]
    edges = tuple(combinations(range(order), 2))
    distances = torch.stack([(x[:, i, 0] - x[:, j, 0]).norm(dim=-1) for i, j in edges], dim=1)
    u = ((distances - inner) / (outer - inner)).clamp(0, 1)
    weights = (1 - u).square() * (1 + 2 * u)
    incidence = x.new_zeros((order, len(edges)))
    for index, (i, j) in enumerate(edges):
        incidence[i, index], incidence[j, index] = 1, -1
    incidence = incidence[:-1]
    minor = (incidence * weights[:, None]) @ incidence.T
    # The determinant polynomial has a well-defined gradient even at rank deficiency.
    from itertools import permutations
    return sum((-1) ** sum(p[i] > p[j] for i, j in combinations(range(order - 1), 2))
               * torch.stack([minor[:, i, j] for i, j in enumerate(p)], dim=1).prod(1)
               for p in permutations(range(order - 1))) / order ** (order - 2)


def fit_coefficients(design, target, ridge):
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    identity = torch.eye(design.shape[1], device=design.device, dtype=design.dtype)
    return torch.linalg.solve(design.T @ design + ridge * identity, design.T @ target)


def energy_force_design(features, positions):
    """Map fixed differentiable scalar features to energy and force design rows."""
    energy = features(positions)
    force = torch.stack([
        -torch.autograd.grad(energy[:, k].sum(), positions, retain_graph=True)[0]
        for k in range(energy.shape[-1])
    ], dim=-1)
    return energy.detach(), force.detach()


def fit_energy_force(energy_design, energy_target, force_design, force_target,
                     ridge, force_weight):
    """Fit shared coefficients with the requested total weight on force MSE."""
    if force_weight < 0:
        raise ValueError("force_weight must be nonnegative")
    columns = energy_design.shape[-1]
    force_scale = (force_weight * energy_target.numel() / force_target.numel()) ** .5
    design = torch.cat((energy_design, force_scale * force_design.reshape(-1, columns)))
    target = torch.cat((energy_target, force_scale * force_target.flatten()))
    return fit_coefficients(design, target, ridge)
