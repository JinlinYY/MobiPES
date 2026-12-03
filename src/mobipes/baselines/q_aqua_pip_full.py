"""Use PIP features in the three-component q-AQUA model."""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from mobipes.baselines.water_target_baselines import BUDGETS, dataset, features
from mobipes.experiments.reporting import write_rows
from mobipes.polarization import GeometryPolarization, envelope, mobius


@torch.no_grad()
def physics(x):
    polar=GeometryPolarization().cuda().double().eval()
    xyz=torch.as_tensor(x,device='cuda',dtype=torch.float64)
    field,dipole=polar.state(xyz)
    b=(xyz[:,:,1:]-xyz[:,:,:1]).sum(2)
    b=b/b.norm(dim=-1,keepdim=True).clamp_min(1e-7)
    local=torch.stack((field.square().sum(-1),dipole.square().sum(-1),
                       (field*dipole).sum(-1),(field*b).sum(-1),(dipole*b).sum(-1)),dim=-1)
    state=torch.cat((local.mean(1),local.max(1).values,local.min(1).values),1)
    prior=torch.cat([mobius(lambda s:polar(batch[:,s]),3) for batch in xyz.split(1024)])
    return state.cpu().numpy(),prior.cpu().numpy(),envelope(xyz,8.,12.).cpu().numpy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlp",action="store_true")
    args=parser.parse_args()
    x,y,split=dataset('q3')
    state,prior,gate=physics(x)
    pip=features(x,True)
    design=np.column_stack((pip,features(x,False),state) if args.mlp else (pip,state))
    residual=y-prior
    rows=[]
    output=Path("results/vpm/water_target_q3_PIP_full_mlp.csv" if args.mlp
                else "results/vpm/water_target_q3_PIP_full.csv")
    if args.mlp:
        from mobipes.experiments.q_aqua_paired import fit
        device="cuda"
        labels,physics_prior,gate_gpu=(torch.as_tensor(v,device=device,dtype=torch.float32)
                                      for v in (y,prior,gate))
        outcome=torch.as_tensor(design,device=device,dtype=torch.float32)
    with threadpool_limits(limits=4):
        for seed in range(101,106):
            pool,val,test=split(seed)
            for budget in BUDGETS:
                n=round(len(pool)*budget/100)
                va=val[:n//5]
                tr=pool[:n-len(va)]
                if args.mlp:
                    normalized=(outcome-outcome[tr].mean(0))/outcome[tr].std(0).clamp_min(1e-5)
                    scores=fit(normalized,labels,physics_prior,tr,va,test,gate=gate_gpu)
                    rows.append(dict(seed=seed,percent=budget,train=len(tr),validation=len(va),test=len(test),**scores))
                    write_rows(output,rows)
                    continue
                scale=StandardScaler().fit(design[tr])
                def transform(ix):
                    z=scale.transform(design[ix])
                    return np.column_stack((z,np.ones(len(ix))))*gate[ix,None]
                a,b,c=map(transform,(tr,va,test))
                choices=[]
                for alpha in (.01,.1,1,10,100):
                    m=Ridge(alpha=alpha,fit_intercept=False).fit(a,residual[tr])
                    choices.append((np.mean((m.predict(b)-residual[va])**2),alpha,m))
                _,alpha,model=min(choices,key=lambda q:q[0])
                err=prior[test]+model.predict(c)-y[test]
                rows.append(dict(seed=seed,percent=budget,train=len(tr),validation=len(va),test=len(test),
                                 alpha=alpha,mae=abs(err).mean(),rmse=np.sqrt((err**2).mean()),
                                 r2=1-(err**2).sum()/((y[test]-y[test].mean())**2).sum()))
                write_rows(output,rows)
            print(seed,flush=True)


if __name__=='__main__':
    main()
