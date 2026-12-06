"""Paired dimer-to-cluster benchmark on PhyNEO total interaction energies."""
import argparse
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn

from mobipes.data.datasets import load
from mobipes.data.splits import exclude_near, partition, signature
from mobipes.encoder import encode, make_backbone
from mobipes.experiments.reporting import metrics, write_rows
from mobipes.experiments.training import fit
from mobipes.polarization import GeometryPolarization, envelope

ORDERS = (3,4,5,8)
BUDGETS = (1,5,10,20,40,60,80,100)


def descriptors(x):
    n = x.shape[1]*3
    i,j = torch.triu_indices(n,n,1,device=x.device)
    xyz = x.flatten(1,2)
    d = (xyz[:,i]-xyz[:,j]).norm(dim=-1)
    kind = (i%3!=0).long()+(j%3!=0).long()
    return torch.cat([torch.quantile(d[:,kind==k],torch.linspace(0,1,12,device=x.device),dim=1).T
                      for k in range(3)],dim=1)


@torch.no_grad()
def embeddings(encoder,x):
    return torch.cat([encode(encoder,b) for b in x.split(256)])


def fit_dimer(z,y,tr,va,seed):
    torch.manual_seed(seed)
    mu,sd=z[tr].mean(0),z[tr].std(0).clamp_min(1e-5)
    norm=(z-mu)/sd
    adapter=nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU()).cuda()
    head=nn.Linear(32,1).cuda()
    opt=torch.optim.AdamW([*adapter.parameters(),*head.parameters()],lr=.001)
    subset=torch.as_tensor(tr,device=z.device)
    best=float('inf')
    for epoch in range(1,101):
        for ix in subset[torch.randperm(len(tr),device=z.device)].split(256):
            loss=(head(adapter(norm[ix])).flatten()-y[ix]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            error=float((head(adapter(norm[va])).flatten()-y[va]).square().mean())
        if error<best:
            best,best_epoch=error,epoch
            saved=[{k:v.detach().clone() for k,v in m.state_dict().items()} for m in (adapter,head)]
        if epoch-best_epoch>=20:
            break
    for m,w in zip((adapter,head),saved):
        m.load_state_dict(w)
        m.eval().requires_grad_(False)
    return lambda value:adapter((value-mu)/sd),head,best_epoch


def run(orders, budgets=BUDGETS, seeds=range(101, 106), screening=None):
    root=Path('results')
    encoder=make_backbone('cuda').eval().requires_grad_(False)
    encoder.load_state_dict(torch.load(root/'q_aqua_ablation_101_pretrain.pt',
                                       map_location='cuda',weights_only=True)['backbone'])
    polar=GeometryPolarization().cuda().double().eval().requires_grad_(False)
    source={k:load('phyneo',k) for k in (2,*orders)}
    xyz={k:torch.as_tensor(x,device='cuda',dtype=torch.float32) for k,(x,_) in source.items()}
    energy={k:torch.as_tensor(y,device='cuda',dtype=torch.float32) for k,(_,y) in source.items()}
    z2=embeddings(encoder,xyz[2])
    sig={k:signature(x) for k,(x,_) in source.items()}
    rows=[]
    for order in orders:
        x=xyz[order]
        subsets=list(combinations(range(order),2))
        with torch.no_grad():
            z=embeddings(encoder,x)
            pairs=torch.stack([embeddings(encoder,x[:,s]) for s in subsets],dim=1)
            field,dipole=(v.float() for v in polar.state(x.double()))
            # Retain all induction orders above pair order in the total-energy target.
            physical=(polar(x.double())-sum(polar(x[:,s].double()) for s in subsets)).float()
            b=(x[:,:,1:]-x[:,:,:1]).sum(2)
            b=b/b.norm(dim=-1,keepdim=True).clamp_min(1e-7)
            values=torch.stack((field.square().sum(-1),dipole.square().sum(-1),
                                (field*dipole).sum(-1),(field*b).sum(-1),(dipole*b).sum(-1)),dim=-1)
            state=torch.cat((values.mean(1),values.max(1).values,values.min(1).values),dim=1)
            distance=descriptors(x)
            gate=envelope(x.double(),8.,12.).float()
        for seed in seeds:
            train,val,test=partition(source[order][0],seed,len(x))
            train=train[exclude_near(sig[order][train],sig[order][np.r_[val,test]])]
            val=val[exclude_near(sig[order][val],sig[order][test])]
            tr2,va2,te2=partition(source[2][0],seed,len(z2))
            ref=source[order][0][np.r_[val,test]]
            sub_sig=np.concatenate([signature(ref[:,s]) for s in subsets])
            keep=exclude_near(sig[2],sub_sig)
            purged=int((~keep[np.r_[tr2,va2]]).sum())
            tr2,va2=tr2[keep[tr2]],va2[keep[va2]]
            adapter,head,best_epoch=fit_dimer(z2,energy[2],tr2,va2,seed)
            with torch.no_grad():
                pair_energy=head(adapter(pairs)).squeeze(-1).sum(1)
                latent=adapter(z)
                dimer_mae=float((head(adapter(z2[te2])).flatten()-energy[2][te2]).abs().mean())
            for percent in budgets:
                budget=round(len(train)*percent/100)
                va=val[:max(1,budget//5)]
                tr=train[:budget-len(va)]
                if len(tr)<2:
                    continue
                if screening is not None:
                    direct = (z - z[tr].mean(0)) / z[tr].std(0).clamp_min(1e-5)
                    zeros = torch.zeros_like(pair_energy)
                    pred, _, _ = fit(direct, None, zeros, torch.ones_like(gate),
                                     energy[order], tr, va, test, seed, 'state')
                    screening(order, seed, percent, test, energy[order][test], {
                        'Pairwise': pair_energy[test],
                        'Pairwise + polarization': (pair_energy + physical)[test],
                        'Direct EquiformerV2 readout': pred,
                    })
                for variant in (('full',) if screening is not None else ('off','full')):
                    enabled=variant=='full'
                    features=torch.cat((latent,distance,state if enabled else torch.zeros_like(state)),1)
                    features=(features-features[tr].mean(0))/features[tr].std(0).clamp_min(1e-5)
                    pred,_,info=fit(features,None,pair_energy+(physical if enabled else 0),
                                    gate if enabled else torch.ones_like(gate),
                                    energy[order],tr,va,test,seed,'state')
                    rows.append(dict(order=order,seed=seed,percent=percent,variant=variant,train=len(tr),
                                     validation=len(va),test=len(test),dimer_purged=purged,
                                     dimer_best_epoch=best_epoch,dimer_test_mae=dimer_mae,
                                     **metrics(pred,energy[order][test]),**info))
                    if screening is not None:
                        screening(order, seed, percent, test, energy[order][test], {'MobiPES': pred})
                if screening is None:
                    write_rows(root/'phyneo_water_dimer_to_cluster.csv',rows)
            print(order,seed,len(test),flush=True)
    if screening is not None:
        return
    summary=[]
    for order in orders:
        for budget in BUDGETS:
            for variant in ('off','full'):
                group=[r for r in rows if (r['order'],r['percent'],r['variant'])==(order,budget,variant)]
                assert len(group)==5
                stat=dict(order=order,percent=budget,variant=variant)
                for key in ('mae','rmse','r2'):
                    score=[r[key] for r in group]
                    stat[key+'_mean'],stat[key+'_sd']=mean(score),stdev(score)
                summary.append(stat)
    write_rows(root/'phyneo_water_dimer_to_cluster_summary.csv',summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orders', type=int, nargs='+', choices=ORDERS, default=ORDERS,
                        help='Target cluster sizes (use 3 4 for the manuscript tasks)')
    run(tuple(dict.fromkeys(parser.parse_args().orders)))


if __name__=='__main__':
    main()
