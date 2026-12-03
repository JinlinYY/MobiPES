"""Transfer a size-independent trimer readout to explicit q-AQUA 4B energies."""
import argparse
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from mobipes.data.datasets import load
from mobipes.data.splits import exclude_near, partition, signature
from mobipes.encoder import encode, make_backbone
from mobipes.experiments.reporting import metrics, write_rows
from mobipes.features import rank_distances
from mobipes.model import make_energy_readout, predict_energy
from mobipes.polarization import GeometryPolarization, envelope, mobius

ROOT=Path('results/vpm')
BUDGETS=(1,5,10,20,40,60,80,100)


@torch.no_grad()
def prepare(x,backbone,polar):
    x=torch.as_tensor(x,device='cuda',dtype=torch.float32)
    latent=torch.cat([encode(backbone,batch) for batch in x.split(256)])
    field,dipole=polar.state(x.double())
    field,dipole=field.float(),dipole.float()
    axis=x[:,:,1:].sum(dim=2)-2*x[:,:,0]
    axis=axis/axis.norm(dim=-1,keepdim=True).clamp_min(1e-7)
    local=torch.stack((field.square().sum(-1),dipole.square().sum(-1),(field*dipole).sum(-1),
                       (field*axis).sum(-1),(dipole*axis).sum(-1)),dim=-1)
    state=torch.cat((local.mean(1),local.max(1).values,local.min(1).values),dim=1)
    features=torch.cat((latent,rank_distances(x)),dim=1)
    prior=mobius(lambda s:polar(x[:,s].double()),x.shape[1]).float()
    return features,state,prior,envelope(x,8.,12.)


def model_features(data,full):
    features,state,prior,gate=data
    if full:
        return torch.cat((features,state),dim=1),prior,gate
    return torch.cat((features,torch.zeros_like(state)),dim=1),torch.zeros_like(prior),torch.ones_like(gate)


def train_readout(data,y,tr,va,seed,initial=None):
    features,prior,gate=data
    center=features[tr].mean(0)
    scale=features[tr].std(0).clamp_min(1e-5)
    features=(features-center)/scale
    torch.manual_seed(seed)
    head = make_energy_readout(features.shape[1], y.device)
    if initial is not None:
        head.load_state_dict(initial)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.001)
    indices=torch.as_tensor(tr,device=y.device)
    best=float('inf')
    start=time.perf_counter()

    def predict(index):
        return predict_energy(head, features[index], prior[index], gate[index])

    for epoch in range(1,101):
        for batch in indices[torch.randperm(len(indices),device=y.device)].split(256):
            loss=(predict(batch)-y[batch]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            mse=float((predict(va)-y[va]).square().mean())
        if mse<best:
            best,best_epoch=mse,epoch
            saved={k:v.detach().clone() for k,v in head.state_dict().items()}
        if epoch-best_epoch>=20:
            break
    head.load_state_dict(saved)
    head.eval()
    return saved,predict,dict(epoch=epoch,best_epoch=best_epoch,validation_mse=best,
                              seconds=time.perf_counter()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct",action="store_true",help="Train the 4B readout without 3B supervision")
    args=parser.parse_args()
    stem="q_aqua_two_to_four" if args.direct else "q_aqua_fourbody_transfer"
    x2,_=load('q-aqua',2)
    if not args.direct:
        x3,y3=load('q-aqua',3)
    x4,y4=load('q-aqua',4)
    s4=signature(x4)
    if not args.direct:
        s3=signature(x3)
    pre,sel,_=partition(x2,101,len(x2))
    seen=signature(x2[np.r_[pre,sel]])
    eligible=np.logical_and.reduce([exclude_near(signature(x4[:,s]),seen)
                                    for s in combinations(range(4),2)])
    backbone=make_backbone('cuda').eval().requires_grad_(False)
    state=torch.load(ROOT/'q_aqua_ablation_101_pretrain.pt',map_location='cuda',weights_only=True)
    backbone.load_state_dict(state['backbone'])
    polar=GeometryPolarization().cuda().double().eval().requires_grad_(False)
    data4=prepare(x4,backbone,polar)
    y4=torch.as_tensor(y4,device='cuda',dtype=torch.float32)
    if not args.direct:
        data3=prepare(x3,backbone,polar)
        y3=torch.as_tensor(y3,device='cuda',dtype=torch.float32)
    rows,audit=[],[]
    for seed in range(101,106):
        tr4,va4,te4=partition(x4,seed,len(x4))
        va4,te4=va4[eligible[va4]],te4[eligible[te4]]
        tr4=tr4[exclude_near(s4[tr4],s4[np.r_[va4,te4]])]
        va4=va4[exclude_near(s4[va4],s4[te4])]
        tr3,va3=(),()
        n_before=0
        if not args.direct:
            held=x4[np.r_[va4,te4]]
            held_triplets=np.concatenate([signature(held[:,s]) for s in combinations(range(4),3)])
            tr3,va3,_=partition(x3,seed,len(x3))
            n_before=len(tr3)+len(va3)
            tr3=tr3[exclude_near(s3[tr3],held_triplets)]
            va3=va3[exclude_near(s3[va3],held_triplets)]
            tr3=tr3[exclude_near(s3[tr3],s3[va3])]
        audit.append(dict(seed=seed,train_3b=len(tr3),validation_3b=len(va3),pruned_3b=n_before-len(tr3)-len(va3),
                          pool_4b=len(tr4),validation_pool_4b=len(va4),test_4b=len(te4)))
        for full in (False,True):
            variant='full' if full else 'none'
            checkpoint=None
            if not args.direct:
                checkpoint,_,_=train_readout(model_features(data3,full),y3,tr3,va3,seed)
            prepared=model_features(data4,full)
            for percent in BUDGETS:
                budget=round(len(tr4)*percent/100)
                va=va4[:budget//5]
                tr=tr4[:budget-len(va)]
                _,predict,info=train_readout(prepared,y4,tr,va,seed,checkpoint)
                with torch.no_grad():
                    values=metrics(predict(te4),y4[te4])
                rows.append(dict(seed=seed,variant=variant,percent=percent,total_4b=budget,train_4b=len(tr),
                                 validation_4b=len(va),test_4b=len(te4),**values,**info))
                print(seed,variant,percent,len(tr),round(values['r2'],4),flush=True)
                write_rows(ROOT/f'{stem}.csv',rows)
            if checkpoint is not None:
                torch.save(checkpoint,ROOT/f'q_aqua_trimer_transfer_{seed}_{variant}.pt')
        write_rows(ROOT/f'{stem}_audit.csv',audit)


if __name__=='__main__':
    main()
