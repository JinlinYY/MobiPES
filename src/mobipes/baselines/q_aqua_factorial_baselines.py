"""Matched intermediate-budget tree and EquiformerV2 baselines."""
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from xgboost import XGBRegressor

from mobipes.data.datasets import load
from mobipes.data.splits import exclude_near, partition, signature
from mobipes.encoder import encode, make_backbone
from mobipes.experiments.q_aqua_paired import fit as fit_equiformer
from mobipes.experiments.reporting import write_rows
from mobipes.features import trimer_distances as geometry
from mobipes.polarization import GeometryPolarization


def main():
    x2,_=load('q-aqua',2)
    x,y=load('q-aqua',3)
    pre,sel,_=partition(x2,101,len(x2))
    seen=signature(x2[np.r_[pre,sel]])
    eligible=np.logical_and.reduce([exclude_near(signature(x[:,s]),seen)
                                    for s in combinations(range(3),2)])
    sig=signature(x)
    xyz=torch.as_tensor(x,device='cuda',dtype=torch.float32)
    polar=GeometryPolarization().cuda().double().eval()
    with torch.no_grad():
        field,dipole=polar.state(xyz.double())
        field,dipole=field.float(),dipole.float()
        bisector=(xyz[:,:,1:]-xyz[:,:,:1]).sum(2)
        bisector=bisector/bisector.norm(dim=-1,keepdim=True).clamp_min(1e-7)
        local=torch.stack((field.square().sum(-1),dipole.square().sum(-1),(field*dipole).sum(-1),
                           (field*bisector).sum(-1),(dipole*bisector).sum(-1)),dim=-1)
        pooled=torch.cat((local.mean(1),local.max(1).values,local.min(1).values),1).cpu().numpy()
        features=np.concatenate((geometry(x),pooled),axis=1)
        backbone=make_backbone('cuda').eval()
        state=torch.load(Path('results/vpm/q_aqua_ablation_101_pretrain.pt'),map_location='cuda',weights_only=True)
        backbone.load_state_dict(state['backbone'])
        latent=torch.cat([encode(backbone,b) for b in xyz.split(256)])
        distances=geometry(x)
        matrix=torch.cat((latent,torch.as_tensor(distances,device='cuda',dtype=latent.dtype)),1)
        target=torch.as_tensor(y,device='cuda',dtype=torch.float32)
    rows=[]
    for seed in range(101,106):
        train,val,test=partition(x,seed,len(x))
        val,test=val[eligible[val]],test[eligible[test]]
        train=train[exclude_near(sig[train],sig[np.r_[val,test]])]
        val=val[exclude_near(sig[val],sig[test])]
        for percent in (20,40,60,80):
            budget=round(len(train)*percent/100)
            va=val[:budget//5]
            tr=train[:budget-len(va)]
            common=dict(seed=seed,percent=percent,train=len(tr),validation=len(va),test=len(test))
            normalized=(matrix-matrix[tr].mean(0))/matrix[tr].std(0).clamp_min(1e-5)
            result=fit_equiformer(normalized,target,torch.zeros_like(target),tr,va,test)
            rows.append(dict(**common,variant='equiformer_direct',
                             **{k:result[k] for k in ('mae','rmse','r2')}))
            for name,design in (('xgboost',distances),('xgboost_state',features)):
                best=float('inf')
                for depth in (2,4,6):
                    model=XGBRegressor(max_depth=depth,n_estimators=1200,learning_rate=.05,
                                       subsample=.9,colsample_bytree=.9,tree_method='hist',
                                       n_jobs=4,random_state=seed,early_stopping_rounds=50)
                    model.fit(design[tr],y[tr],eval_set=[(design[va],y[va])],verbose=False)
                    if model.best_score<best:
                        best,selected=model.best_score,model
                err=selected.predict(design[test])-y[test]
                rows.append(dict(**common,variant=name,mae=float(np.abs(err).mean()),
                                 rmse=float(np.sqrt(np.mean(err**2))),
                                 r2=float(1-np.sum(err**2)/np.sum((y[test]-y[test].mean())**2))))
            write_rows(Path('results/vpm/q_aqua_factorial_baselines_middle.csv'),rows)
            print(seed,percent,[(r['variant'],round(r['r2'],4)) for r in rows[-3:]],flush=True)
        print(seed,flush=True)


if __name__=='__main__':
    main()
