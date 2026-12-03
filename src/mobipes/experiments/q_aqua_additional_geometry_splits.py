"""Additional fixed geometry holdouts for the three q-AQUA trimer models."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from mobipes.baselines.q_aqua_pip_full import physics
from mobipes.baselines.water_target_baselines import features
from mobipes.data.datasets import load
from mobipes.data.splits import exclude_near, partition, signature
from mobipes.encoder import encode, make_backbone
from mobipes.experiments.q_aqua_paired import fit
from mobipes.experiments.reporting import write_rows

ROOT=Path('results/vpm')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--middle",action="store_true")
    args=parser.parse_args()
    xyz,y=load('q-aqua',3)
    x2,_=load('q-aqua',2)
    tr2,va2,_=partition(x2,101,len(x2))
    seen=signature(x2[np.r_[tr2,va2]])
    sig=signature(xyz)
    oo=np.stack([np.linalg.norm(xyz[:,i,0]-xyz[:,j,0],axis=1)
                 for i,j in combinations(range(3),2)],axis=1)
    state,prior,gate=physics(xyz)
    pip=features(xyz,True)
    dist=features(xyz,False)
    device='cuda'
    model=make_backbone(device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(ROOT/'q_aqua_ablation_101_pretrain.pt',map_location=device,weights_only=True)['backbone'])
    with torch.no_grad():
        x=torch.as_tensor(xyz,device=device,dtype=torch.float32)
        latent=torch.cat([encode(model,b) for b in x.split(256)]).cpu().numpy()
    base=np.column_stack((latent,dist))
    full=np.column_stack((base,state))
    t,p,g=(torch.as_tensor(v,device=device,dtype=torch.float32) for v in (y,prior,gate))
    rows=[]
    with threadpool_limits(limits=4):
        cases=(('close_contact',-oo.min(1)),('uneven',oo.max(1)-oo.min(1)))
        if args.middle:
            cases+= (('extended',oo.max(1)),)
        for name,score in cases:
            threshold=np.quantile(score,.85)
            candidate=np.flatnonzero(score>=threshold)
            eligible=np.logical_and.reduce([exclude_near(signature(xyz[candidate][:,s]),seen)
                                            for s in combinations(range(3),2)])
            test=candidate[eligible]
            dev=np.flatnonzero(score<threshold)
            dev=dev[exclude_near(sig[dev],sig[test],.05)]
            for seed in range(101,106):
                a,b,c=partition(xyz,seed,len(xyz))
                pool=a[np.isin(a,dev)]
                val=np.r_[b[np.isin(b,dev)],c[np.isin(c,dev)]]
                pool=pool[exclude_near(sig[pool],sig[val])]
                assert not (set(pool)&set(val) or set(pool)&set(test) or set(val)&set(test))
                for budget in ((5,20,40) if args.middle else (1,10,100)):
                    n=round(len(pool)*budget/100)
                    va=val[:n//5]
                    tr=pool[:n-len(va)]
                    common=dict(split=name,threshold_angstrom=abs(threshold),seed=seed,budget=budget,
                                train=len(tr),validation=len(va),test=len(test))
                    scaler=StandardScaler().fit(pip[tr])
                    a1,b1,c1=(scaler.transform(pip[ix]) for ix in (tr,va,test))
                    models=[Ridge(alpha=r).fit(a1,y[tr]) for r in (.01,.1,1,10,100)]
                    pred=min(models,key=lambda m:np.mean((m.predict(b1)-y[va])**2)).predict(c1)
                    err=pred-y[test]
                    rows.append(dict(**common,model='PIP',mae=abs(err).mean(),rmse=np.sqrt((err**2).mean()),
                                     r2=1-(err**2).sum()/((y[test]-y[test].mean())**2).sum()))
                    for model_name,data,is_full in (('Equiformer_direct',base,False),('Equiformer_full',full,True)):
                        norm=StandardScaler().fit(data[tr]).transform(data)
                        f=torch.as_tensor(norm,device=device,dtype=torch.float32)
                        metrics=fit(f,t,p if is_full else torch.zeros_like(p),tr,va,test,
                                    gate=g if is_full else None)
                        rows.append(dict(**common,model=model_name,
                                         **{k:metrics[k] for k in ('mae','rmse','r2')}))
                    write_rows(ROOT/('q_aqua_geometry_middle.csv' if args.middle else 'q_aqua_additional_geometry_splits.csv'),rows)
                print(name,seed,len(test),flush=True)


if __name__=='__main__':
    main()
