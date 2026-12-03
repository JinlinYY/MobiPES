"""Target-order-only deep baselines with the paired q-AQUA protocols."""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mobipes.data.datasets import load
from mobipes.data.splits import exclude_near, partition, signature
from mobipes.encoder import encode, make_backbone
from mobipes.experiments.reporting import metrics, write_rows
from mobipes.features import rank_distances
from mobipes.features import trimer_distances as geometry

ROOT=Path('results/vpm')
BUDGETS=(1,5,10,20,40,60,80,100)


def train_target(x,distances,y,tr,va,te,seed,batch_size,epochs,last_block=False):
    torch.manual_seed(seed)
    backbone=make_backbone(x.device)
    head=nn.Sequential(nn.Linear(32+distances.shape[1]+15,256),nn.SiLU(),
                       nn.Linear(256,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),
                       nn.Linear(128,1)).to(x.device)
    if last_block:
        backbone.eval().requires_grad_(False)
        backbone.blocks[-1].requires_grad_(True)
    parameters=[p for p in backbone.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([*parameters,*head.parameters()],lr=.001)
    idx=torch.as_tensor(tr,device=x.device)
    mean=distances[idx].mean(0)
    scale=distances[idx].std(0).clamp_min(1e-5)
    normalized=(distances-mean)/scale
    zero=torch.zeros((len(x),15),device=x.device,dtype=x.dtype)
    static=torch.cat((normalized,zero),dim=1)
    best=float('inf')

    def predict(indices):
        return head(torch.cat((encode(backbone,x[indices]),static[indices]),dim=1)).flatten()

    @torch.no_grad()
    def evaluate(indices):
        return torch.cat([predict(part) for part in torch.as_tensor(indices,device=x.device).split(batch_size)])

    for epoch in range(1,epochs+1):
        if not last_block:
            backbone.train()
        else:
            backbone.blocks[-1].train()
        head.train()
        for part in idx[torch.randperm(len(idx),device=x.device)].split(batch_size):
            loss=(predict(part)-y[part]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        backbone.eval()
        head.eval()
        validation=float((evaluate(va)-y[va]).square().mean())
        if not np.isfinite(validation):
            raise RuntimeError('Nonfinite validation loss')
        if validation<best:
            best,best_epoch=validation,epoch
            weights=[{k:v.detach().clone() for k,v in model.state_dict().items()}
                     for model in (backbone,head)]
        if epoch-best_epoch>=20:
            break
    for model,state in zip((backbone,head),weights):
        model.load_state_dict(state)
    return dict(**metrics(evaluate(te),y[te]),epochs=epoch,best_epoch=best_epoch,
                validation_mse=best)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orders',type=int,nargs='+',choices=(3,4),default=[3,4])
    parser.add_argument('--seeds',type=int,nargs='+',default=list(range(101,106)))
    parser.add_argument('--budgets',type=int,nargs='+',choices=BUDGETS,default=list(BUDGETS))
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--batch-size',type=int,default=512)
    parser.add_argument('--output',type=Path,default=ROOT/'q_aqua_target_order_only.csv')
    parser.add_argument('--last-block',action='store_true')
    args=parser.parse_args()
    x2,_=load('q-aqua',2)
    pre,sel,_=partition(x2,101,len(x2))
    seen=signature(x2[np.r_[pre,sel]])
    rows=[]
    if args.output.exists():
        with args.output.open(newline='') as stream:
            rows=list(csv.DictReader(stream))
    done={(int(r['order']),int(r['seed']),int(r['percent'])) for r in rows}
    for order in args.orders:
        source,target=load('q-aqua',order)
        xyz=torch.as_tensor(source,device='cuda',dtype=torch.float32)
        y=torch.as_tensor(target,device='cuda',dtype=torch.float32)
        distances=(torch.as_tensor(geometry(source),device='cuda',dtype=torch.float32)
                   if order==3 else rank_distances(xyz))
        sig=signature(source)
        eligible=np.logical_and.reduce([exclude_near(signature(source[:,s]),seen)
                                        for s in combinations(range(order),2)])
        for seed in args.seeds:
            tr,va,te=partition(source,seed,len(source))
            va,te=va[eligible[va]],te[eligible[te]]
            tr=tr[exclude_near(sig[tr],sig[np.r_[va,te]])]
            va=va[exclude_near(sig[va],sig[te])]
            for percent in args.budgets:
                if (order,seed,percent) in done:
                    continue
                total=round(len(tr)*percent/100)
                valid=va[:total//5]
                train=tr[:total-len(valid)]
                info=train_target(xyz,distances,y,train,valid,te,seed,args.batch_size,args.epochs,args.last_block)
                row=dict(order=order,seed=seed,percent=percent,total_labels=total,train=len(train),
                         validation=len(valid),test=len(te),**info)
                rows.append(row)
                write_rows(args.output,rows)
                print(row,flush=True)


if __name__=='__main__':
    main()
