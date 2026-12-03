"""Geometry and hydrogen-bond features for water clusters."""
from itertools import permutations, product

import numpy as np
import torch


def trimer_distances(x):
    flat = x.reshape(-1, 9, 3)
    distance = np.linalg.norm(flat[:, :, None] - flat[:, None, :], axis=-1)
    left, right = np.triu_indices(9, 1)
    features = None
    for molecules in permutations(range(3)):
        for flips in product((False, True), repeat=3):
            index = [3*m+i for m, flip in zip(molecules, flips)
                     for i in ((0, 2, 1) if flip else (0, 1, 2))]
            candidate = distance[:, np.asarray(index)[left], np.asarray(index)[right]]
            if features is None:
                features = candidate
                continue
            different = candidate != features
            first = different.argmax(axis=1)
            row = np.arange(len(x))
            smaller = candidate[row, first] < features[row, first]
            features[smaller] = candidate[smaller]
    return features


def rank_distances(x):
    """Eleven rank samples per atom-pair class, independent of cluster size."""
    n=x.shape[1]
    coordinates=x.reshape(len(x),3*n,3)
    i,j=torch.triu_indices(3*n,3*n,1,device=x.device)
    distances=(coordinates[:,i]-coordinates[:,j]).norm(dim=-1)
    types=(i%3!=0).long()+(j%3!=0).long()
    within=i//3==j//3
    groups=[]
    for same,classes in ((True,(1,2)),(False,(0,1,2))):
        for kind in classes:
            ordered=distances[:,(within==same)&(types==kind)].sort(dim=1).values
            index=torch.linspace(0,ordered.shape[1]-1,11,device=x.device)
            low=index.floor().long()
            high=index.ceil().long()
            weight=index-low
            groups.append(ordered[:,low]*(1-weight)+ordered[:,high]*weight)
    return torch.cat(groups,dim=1)


def hydrogen_bonds(x):
    """Smooth directional scores on the six ordered water-water edges."""
    oxy = x[:, :, 0]
    oh = x[:, :, 1:] - oxy[:, :, None]
    ha = oxy[:, None, :, None] - x[:, :, None, 1:]
    dist = ha.norm(dim=-1)
    cosine = (oh[:, :, None] * ha).sum(-1) / (oh.norm(dim=-1)[:, :, None] * dist).clamp_min(1e-7)
    weight = torch.sigmoid((2.5-dist)*8) * ((1+cosine.clamp(-1, 1))/2).pow(6)
    edges = ~torch.eye(3, dtype=torch.bool, device=x.device)
    scores = weight.sum(-1)
    left, right = torch.triu_indices(3, 3, 1, device=x.device)
    undirected = (scores+scores.transpose(1, 2))[:, left, right]
    return scores[:, edges].sort(1).values, (undirected > .35).sum(1)
