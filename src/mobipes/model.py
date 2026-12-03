"""MobiPES energy prediction and polarization-state features."""
from itertools import combinations

import torch
from torch import nn

from .encoder import encode
from .features import trimer_distances
from .polarization import COULOMB_KCAL_ANGSTROM, mobius


def make_energy_readout(input_width, device):
    """Construct the scalar MobiPES correction network."""
    return nn.Sequential(
        nn.Linear(input_width, 256), nn.SiLU(),
        nn.Linear(256, 256), nn.SiLU(),
        nn.Linear(256, 128), nn.SiLU(),
        nn.Linear(128, 1),
    ).to(device)


def predict_energy(readout, features, prior, gate):
    """Add the gated short-range correction to the polarization prior."""
    return prior + gate * readout(features).flatten()


@torch.no_grad()
def trimer_features(x, backbone, coordinates, subset_state):
    """Combine the 32 encoder, 36 distance, and 15 polarization-state features."""
    latent = torch.cat([encode(backbone, batch) for batch in x.split(256)])
    geometry = torch.as_tensor(trimer_distances(coordinates), device=x.device, dtype=x.dtype)
    local_state = subset_state[:, -3:, -5:]
    state = torch.cat((local_state.mean(1), local_state.max(1).values, local_state.min(1).values), dim=1)
    return torch.cat((latent, geometry, state), dim=1)


@torch.no_grad()
def projected_inputs(x, backbone, polar):
    """Stack invariant site features with one signed block for each subcluster."""
    n = x.shape[1]
    features, strengths, signs = [], [], []
    for k in range(2, n+1):
        for subset in combinations(range(n), k):
            cluster = x[:, subset]
            field, dipole = polar.state(cluster.double())
            field, dipole = field.float(), dipole.float()
            bonds = cluster[:,:,1:] - cluster[:,:,:1]
            bisector = bonds.sum(2)
            bisector = bisector / bisector.norm(dim=-1, keepdim=True).clamp_min(1e-7)
            strength = (field*dipole).sum(-1)
            invariant = torch.stack((field.square().sum(-1), dipole.square().sum(-1),
                                     strength, (field*bisector).sum(-1),
                                     (dipole*bisector).sum(-1)), dim=-1)
            local = torch.cat([encode(backbone,b.reshape(-1,1,3,3))
                               for b in cluster.split(512)]).reshape(len(x),k,-1)
            features.append(torch.cat((local,invariant),-1))
            strengths.append(strength)
            signs.extend([(-1)**(n-k)]*k)
    return torch.cat(features,1), torch.cat(strengths,1), x.new_tensor(signs)


def response_increment(response, local, mean, sd, bounded):
    values,strength,sign = local
    normalized = (values-mean)/sd
    if bounded:
        normalized = normalized.clamp(-6,6)
    factor = response(normalized).squeeze(-1)
    if bounded:
        # Limit the learned local correction to half the fixed local induction energy.
        factor = (0.25*COULOMB_KCAL_ANGSTROM/100)*factor.tanh()
    return (factor.double()*strength.double()*100*sign).sum(1).float()


@torch.no_grad()
def prepare_response_inputs(x,backbone,polar):
    """Compute the irreducible polarization energy and subset state features."""
    x = torch.as_tensor(x, device=next(backbone.parameters()).device, dtype=torch.float32)
    prior=mobius(lambda s:polar(x[:,s].double()),x.shape[1]).float()
    local=projected_inputs(x,backbone,polar)
    return x,prior,local
