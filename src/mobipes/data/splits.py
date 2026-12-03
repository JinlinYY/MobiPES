"""Group and screen molecular configurations for evaluation."""
import hashlib

import numpy as np
from scipy.spatial import cKDTree


def partition(x, seed, limit):
    flat = x.reshape(len(x),-1,3)
    i,j = np.triu_indices(flat.shape[1],1)
    # Group congruent distance signatures even if the atom order is permuted.
    signature = np.sort(np.rint(np.linalg.norm(flat[:,i]-flat[:,j],axis=-1)*1e4).astype(np.int32),axis=1)
    keys = np.fromiter((int.from_bytes(hashlib.blake2b(row.tobytes(),digest_size=8,
                       key=str(seed).encode()).digest(),'little')%100 for row in signature),dtype=int)
    train = np.flatnonzero(keys<70)
    rng = np.random.default_rng(seed)
    return rng.permutation(train)[:limit], np.flatnonzero((keys>=70)&(keys<85)), np.flatnonzero(keys>=85)


def parent_partition(groups, seed, limit):
    keys = np.array([int.from_bytes(hashlib.blake2b(row.tobytes(), digest_size=8,
                     key=str(seed).encode()).digest(), 'little') % 100 for row in groups])
    train = np.random.default_rng(seed).permutation(np.flatnonzero(keys < 70))[:limit]
    return train, np.flatnonzero((keys >= 70) & (keys < 85)), np.flatnonzero(keys >= 85)


def signature(x):
    atoms = x.reshape(len(x), -1, 3)
    left, right = np.triu_indices(atoms.shape[1], 1)
    return np.sort(np.linalg.norm(atoms[:,left]-atoms[:,right], axis=-1), axis=1)


def exclude_near(query, reference, tolerance=.001):
    return cKDTree(reference).query(query, k=1, p=np.inf, distance_upper_bound=tolerance)[0] == np.inf
