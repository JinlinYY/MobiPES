"""Validation-only tuning of the three-component q-AQUA model."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from mobipes.data.datasets import load
from mobipes.data.splits import exclude_near, partition, signature
from mobipes.encoder import make_backbone
from mobipes.experiments.reporting import metrics, write_rows
from mobipes.experiments.training import fit
from mobipes.model import prepare_response_inputs, trimer_features
from mobipes.polarization import GeometryPolarization, envelope

CANDIDATES=((5.,9.,.001),(8.,12.,.001),(8.,12.,.0006))
BUDGETS=(1,5,10,20,40,60,80,100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(101, 106)))
    parser.add_argument('--percentages', type=int, nargs='+', choices=BUDGETS, default=BUDGETS)
    parser.add_argument('--output-dir', type=Path, default=Path('results/vpm'))
    args = parser.parse_args()
    root=Path('results/vpm')
    x2,_=load('q-aqua',2)
    x3,y3=load('q-aqua',3)
    backbone=make_backbone('cuda').eval().requires_grad_(False)
    checkpoint=torch.load(root/'q_aqua_ablation_101_pretrain.pt',map_location='cuda',weights_only=True)
    backbone.load_state_dict(checkpoint['backbone'])
    polar=GeometryPolarization().cuda().double().eval().requires_grad_(False)
    x,prior,local=prepare_response_inputs(x3,backbone,polar)
    target=torch.as_tensor(y3,device=x.device,dtype=x.dtype)
    inputs = trimer_features(x, backbone, x3, local[0])
    gates={(inner,outer):envelope(x,inner,outer) for inner,outer,_ in CANDIDATES}
    pre,sel,_=partition(x2,101,len(x2))
    seen=signature(x2[np.r_[pre,sel]])
    eligible=np.logical_and.reduce([exclude_near(signature(x3[:,s]),seen) for s in combinations(range(3),2)])
    sig=signature(x3)
    rows=[]
    history=[]
    for seed in args.seeds:
        train,val,test=partition(x3,seed,len(x3))
        val,test=val[eligible[val]],test[eligible[test]]
        train=train[exclude_near(sig[train],sig[np.r_[val,test]])]
        val=val[exclude_near(sig[val],sig[test])]
        for pct in args.percentages:
            n=round(len(train)*pct/100)
            va=val[:n//5]
            tr=train[:n-len(va)]
            features=(inputs-inputs[tr].mean(0))/inputs[tr].std(0).clamp_min(1e-5)
            common=dict(seed=seed,percent=pct,train=len(tr),validation=len(va),test=len(test))
            best=None
            for inner,outer,lr in CANDIDATES:
                prediction,_,info=fit(features,local,prior,gates[inner,outer],
                                      target,tr,va,test,seed,'state',learning_rate=lr)
                candidate=dict(**common,inner=inner,outer=outer,learning_rate=lr,**info)
                history.append(candidate)
                if best is None or candidate['validation_mse']<best['validation_mse']:
                    best,best_prediction=candidate,prediction
            row=dict(**best,**metrics(best_prediction,target[test]))
            rows.append(row)
            write_rows(args.output_dir/'q_aqua_final_tuned.csv',rows)
            write_rows(args.output_dir/'q_aqua_final_tuning_validation.csv',history)
            print(seed,pct,round(row['r2'],5),(row['inner'],row['outer'],row['learning_rate']),flush=True)


if __name__=='__main__':
    main()
