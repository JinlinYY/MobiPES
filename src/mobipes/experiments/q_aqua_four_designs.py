"""Paired tests of dimer-learned response, fixed basis, and chemical constraints."""
import csv
from itertools import combinations
from pathlib import Path

import torch
from torch import nn

from mobipes.data.datasets import load
from mobipes.data.splits import partition
from mobipes.encoder import encode, make_backbone
from mobipes.experiments.q_aqua_paired import fit
from mobipes.experiments.reporting import write_rows
from mobipes.features import hydrogen_bonds
from mobipes.features import trimer_distances as geometry
from mobipes.polarization import (
    GeometryPolarization,
    envelope,
    fit_coefficients,
    mobius,
)


def main():
    torch.manual_seed(101)
    device = 'cuda'
    folder = Path('results/vpm')
    backbone = make_backbone(device).eval().requires_grad_(False)
    backbone.load_state_dict(torch.load(folder/'q_aqua_ablation_101_pretrain.pt',
                                       map_location=device, weights_only=True)['backbone'])

    def data(order):
        x, y = load('q-aqua', order)
        return (torch.as_tensor(x, device=device), torch.as_tensor(y, device=device, dtype=torch.float32),
                *partition(x, 101, len(x)))

    @torch.no_grad()
    def encode_all(x):
        return torch.cat([encode(backbone, part) for part in x.split(256)])

    dimer, y2, tr2, va2, te2 = data(2)
    dimer = dimer.float()
    z2 = encode_all(dimer)
    mean = z2[tr2].mean(0)
    sd = z2[tr2].std(0).clamp_min(1e-6)
    z2 = (z2-mean)/sd
    fixed = GeometryPolarization().cuda().eval().requires_grad_(False)
    learned = GeometryPolarization().cuda().eval()
    basis = nn.Sequential(nn.Linear(z2.shape[-1], 128), nn.SiLU(),
                          nn.Linear(128, 128), nn.SiLU()).cuda()
    random_state = {key: value.detach().clone() for key, value in basis.state_dict().items()}
    head = nn.Linear(128, 1).cuda()
    opt = torch.optim.AdamW([*learned.local.parameters(), learned.damping, *basis.parameters(), *head.parameters()], lr=.001)
    dimer_gate = envelope(dimer)
    dimer = dimer.double()
    tr2 = torch.as_tensor(tr2, device=device)

    def pair(index):
        short = head(basis(z2[index])).flatten()*dimer_gate[index]
        return learned(dimer[index]).float()+short

    best = float('inf')
    history = []
    for epoch in range(1, 101):
        for index in tr2[torch.randperm(len(tr2), device=device)].split(1024):
            prediction = pair(index)
            loss = nn.functional.smooth_l1_loss(prediction, y2[index])
            # Keep the weakly identified physical parameters near their reference.
            loss = loss + .01*(learned.local.weight.square().sum()+learned.local.bias.square().sum()+learned.damping.square())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            validation = float((pair(va2)-y2[va2]).abs().mean())
        history.append(dict(epoch=epoch, validation_mae=validation))
        if validation < best:
            best, best_epoch = validation, epoch
            weights = [{k: v.detach().clone() for k,v in module.state_dict().items()}
                       for module in (learned, basis, head)]
        if epoch-best_epoch >= 20:
            break
    for module, weight in zip((learned,basis,head),weights):
        module.load_state_dict(weight)
        module.requires_grad_(False)
    with torch.no_grad():
        before = pair(te2).clone()
    write_rows(folder/'q_aqua_physics_dimer_history.csv', history)
    torch.save(dict(polarization=weights[0],basis=weights[1],head=weights[2],
                    mean=mean,scale=sd,best_epoch=best_epoch), folder/'q_aqua_physics_dimer.pt')
    print(f'Dimer best epoch {best_epoch}/{epoch}, MAE {best:.5f}', flush=True)

    x, y, train, val, test = data(3)
    x = x.float()
    gate = envelope(x)
    with torch.no_grad():
        priors = {'zero': torch.zeros_like(y), 'fixed': mobius(lambda s: fixed(x[:,s].double()),3).float(),
                  'learned': mobius(lambda s: learned(x[:,s].double()),3).float()}
        distance = torch.as_tensor(geometry(x.cpu().numpy()), device=device)
        z3 = encode_all(x)
        features = torch.cat((z3, distance, distance.clamp_min(.5).reciprocal()), dim=1)
        angles, topology = hydrogen_bonds(x)

    def result(prediction):
        err = prediction-y[test]
        return dict(mae=float(err.abs().mean()), rmse=float(err.square().mean().sqrt()),
                    r2=float(1-err.square().sum()/(y[test]-y[test].mean()).square().sum()))

    rows = [dict(experiment='prior', variant=name, percent=0, train=0, **result(prior[test]))
            for name, prior in priors.items()]
    stem = folder/'q_aqua_four_designs.csv'

    def save():
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with stem.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    save()
    scan_rows = []
    with torch.no_grad():
        z_subsets = {s: (encode_all(x[:,s])-mean)/sd
                     for k in (1,2,3) for s in combinations(range(3),k)}
        bases = {'learned': mobius(lambda s: basis(z_subsets[s]), 3)}
        basis.load_state_dict(random_state)
        bases['random'] = mobius(lambda s: basis(z_subsets[s]), 3)
        basis.load_state_dict(weights[1])
    for percent in (1,5,10,25,50,100):
        selected = train[:round(len(train)*percent/100)]
        n = len(selected)
        for name, feature in bases.items():
            center = feature[selected].mean(0)
            width = feature[selected].std(0).clamp_min(1e-6)
            design = (feature-center)/width
            design = torch.cat((design, torch.ones_like(design[:,:1])),1).double()
            for constrained in (False,True) if name == 'learned' else (True,):
                phi = design*gate[:,None] if constrained else design
                residual = (y-priors['fixed']).double()
                weights_ridge = [fit_coefficients(phi[selected],residual[selected],r) for r in (.01,.1,1.,10.,100.)]
                coef = min(weights_ridge, key=lambda w: float((phi[val]@w-residual[val]).square().mean()))
                rows.append(dict(experiment='convex', variant=name+('_gated' if constrained else '_ungated'),
                                 percent=percent,train=n,**result((phi[test]@coef).float()+priors['fixed'][test])))
                if percent == 10 and name == 'learned':
                    for shift in (0,2,4,6,8,12,20,100):
                        probe = x[test[:128]].clone()
                        probe[:,2,:,0] += shift
                        with torch.no_grad():
                            probe_feature = mobius(lambda s: basis((encode_all(probe[:,s])-mean)/sd),3)
                        p = ((probe_feature-center)/width).double()
                        p = torch.cat((p,torch.ones_like(p[:,:1])),1)
                        probe.requires_grad_()
                        switch = envelope(probe)
                        # Gate derivative is isolated by holding the encoded features fixed.
                        energy = (p@coef)*switch if constrained else p@coef
                        grad = torch.autograd.grad(energy.sum(),probe)[0] if constrained else None
                        scan_rows.append(dict(shift_angstrom=shift,gated=constrained,
                                              short_range_max=float(energy.detach().abs().max()),
                                              gate_force_max=float(grad.detach().abs().max()) if grad is not None else None))
        for name in ('zero','fixed','learned','directional'):
            extra = angles if name == 'directional' else torch.zeros_like(angles)
            feature = torch.cat((features,extra),1)
            feature = (feature-feature[selected].mean(0))/feature[selected].std(0).clamp_min(1e-5)
            prior = priors['fixed' if name == 'directional' else name]
            metrics = fit(feature,y,prior,selected,val,test,group=topology,gate=gate)
            rows.append(dict(experiment='nonlinear',variant=name,percent=percent,train=n,**metrics))
            print(percent,name,metrics['r2'],flush=True)
            save()
    write_rows(folder/'q_aqua_dissociation_scan.csv',scan_rows)
    with torch.no_grad():
        drift = float((before-pair(te2)).abs().max())
    print(f'Frozen dimer prediction drift {drift}',flush=True)


if __name__ == '__main__':
    main()
