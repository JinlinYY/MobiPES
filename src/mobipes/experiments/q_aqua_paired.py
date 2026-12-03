"""Supervised nonlinear readout of frozen EquiformerV2 and trimer distances."""
import csv
from pathlib import Path

import torch
from torch import nn

from mobipes.data.datasets import load
from mobipes.data.splits import partition
from mobipes.encoder import encode, make_backbone
from mobipes.features import trimer_distances as geometry
from mobipes.polarization import COULOMB_KCAL_ANGSTROM, Polarization, mobius


def main():
    torch.manual_seed(101)
    device = 'cuda'
    root = Path('results/vpm')
    x, y = load('q-aqua', 3)
    train, val, test = partition(x, 101, len(x))
    model = make_backbone(device).eval()
    state = torch.load(root/'q_aqua_ablation_101_pretrain.pt', map_location=device, weights_only=True)
    model.load_state_dict(state['backbone'])
    with torch.no_grad():
        latent = torch.cat([encode(model, batch) for batch in
                            torch.as_tensor(x, device=device, dtype=torch.float32).split(256)])
    distance = torch.as_tensor(geometry(x), device=device, dtype=torch.float32)
    features = torch.cat((latent, distance, distance.clamp_min(.5).reciprocal()), dim=1)
    target = torch.as_tensor(y, device=device, dtype=torch.float32)
    polar = Polarization(energy_scale=COULOMB_KCAL_ANGSTROM).to(device).double()
    with torch.no_grad():
        polar.charge.fill_(-.417)
        polar.response.copy_(torch.expm1(polar.response.new_tensor(1/1.45-.5)).log())
        xyz = torch.as_tensor(x, device=device, dtype=torch.float64)
        physical = mobius(lambda subset: polar(xyz[:, subset]), 3).float()
    rows = []
    for percent in (1, 5, 10, 25, 50, 100):
        budget = round(len(train)*percent/100)
        selected = train[:budget]
        normalized = (features-features[selected].mean(0))/features[selected].std(0).clamp_min(1e-5)
        for name, prior in (('direct', torch.zeros_like(physical)), ('polarization_mobius', physical)):
            metrics = fit(normalized, target, prior, selected, val, test)
            row = dict(seed=101, percent=percent, train=budget, validation=len(val), test=len(test),
                       variant=name, **metrics)
            rows.append(row)
            print(row, flush=True)
            with (root/'q_aqua_equiformer_paired.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)


def fit(features, target, prior, train, val, test, group=None, gate=None, return_head=False):
    torch.manual_seed(101)
    device = features.device
    head = nn.Sequential(nn.Linear(features.shape[1], 256), nn.SiLU(),
                         nn.Linear(256, 256), nn.SiLU(),
                         nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    best = float('inf')
    train_index = torch.as_tensor(train, device=device)
    residual = target-prior
    if gate is None:
        gate = torch.ones_like(target)
    for epoch in range(1, 101):
        for idx in train_index[torch.randperm(len(train), device=device)].split(256):
            loss = (head(features[idx]).flatten()*gate[idx]-residual[idx]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mse = float((head(features[val]).flatten()*gate[val]-residual[val]).square().mean())
        if mse < best:
            best, best_epoch = mse, epoch
            weights = {key: value.detach().clone() for key, value in head.state_dict().items()}
        if epoch-best_epoch >= 20:
            break
    head.load_state_dict(weights)
    with torch.no_grad():
        truth = target[test]
        error = head(features[test]).flatten()*gate[test]+prior[test]-truth
        result = dict(best_epoch=best_epoch, epochs=epoch, mae=float(error.abs().mean()),
                    rmse=float(error.square().mean().sqrt()),
                    r2=float(1-error.square().sum()/(truth-truth.mean()).square().sum()))
        if group is not None:
            for topology in range(4):
                mask = group[test] == topology
                result[f"n_topology_{topology}"] = int(mask.sum())
                result[f"mae_topology_{topology}"] = float(error[mask].abs().mean()) if mask.any() else None
        return (result, head) if return_head else result


if __name__ == '__main__':
    main()
