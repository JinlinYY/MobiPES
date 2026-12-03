"""Held-out extended geometries and label-free dissociation scans for q-AQUA."""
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
SHIFTS=(0,2,4,6,8,12,20,50,100)
STEP=.01


def main():
    xyz,y=load('q-aqua',3)
    x2,_=load('q-aqua',2)
    pre,sel,_=partition(x2,101,len(x2))
    seen2=signature(x2[np.r_[pre,sel]])
    sig=signature(xyz)
    extent=np.maximum.reduce([np.linalg.norm(xyz[:,i,0]-xyz[:,j,0],axis=-1)
                              for i,j in combinations(range(3),2)])
    threshold=np.quantile(extent,.85)
    candidate=np.flatnonzero(extent>=threshold)
    eligible=np.logical_and.reduce([exclude_near(signature(xyz[candidate][:,s]),seen2)
                                    for s in combinations(range(3),2)])
    test=candidate[eligible]
    dev=np.flatnonzero(extent<threshold)
    dev=dev[exclude_near(sig[dev],sig[test],.05)]
    # A fixed scan panel sampled from the held-out geometries.
    probe=xyz[np.random.default_rng(101).choice(test,64,replace=False)].copy()
    direction=probe[:,2,0]-(probe[:,0,0]+probe[:,1,0])/2
    direction/=np.linalg.norm(direction,axis=-1,keepdims=True).clip(min=1e-8)
    scans=[]
    for shift in SHIFTS:
        for delta in (-STEP,0,STEP):
            moved=probe.copy()
            moved[:,2]+=(shift+delta)*direction[:,None]
            scans.append(moved)
    all_xyz=np.concatenate((xyz,*scans))
    state,prior,gate=physics(all_xyz)
    pip=features(all_xyz,True)
    distance=features(all_xyz,False)
    device='cuda'
    model=make_backbone(device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(ROOT/'q_aqua_ablation_101_pretrain.pt',map_location=device,weights_only=True)['backbone'])
    with torch.no_grad():
        position=torch.as_tensor(all_xyz,device=device,dtype=torch.float32)
        latent=torch.cat([encode(model,b) for b in position.split(256)]).cpu().numpy()
    eq=np.column_stack((latent,distance,state))
    rows,scans_out=[],[]
    truth=y[test]
    far_bins=np.array_split(test[np.argsort(extent[test])],3)
    all_indices=np.r_[test,np.arange(len(xyz),len(all_xyz))]

    def record(seed,budget,name,pred,short):
        for band,ind in [('all',np.arange(len(test))),*((f'band_{i+1}',np.flatnonzero(np.isin(test,b)))
                                                         for i,b in enumerate(far_bins))]:
            e=pred[:len(test)][ind]-truth[ind]
            rows.append(dict(seed=seed,budget=budget,model=name,band=band,n=len(ind),
                             threshold_angstrom=threshold,dev_pool=len(dev),
                             mae=abs(e).mean(),rmse=np.sqrt((e**2).mean()),
                             r2=1-(e**2).sum()/((truth[ind]-truth[ind].mean())**2).sum()))
        p=pred[len(test):].reshape(len(SHIFTS),3,len(probe))
        s=short[len(test):].reshape(p.shape)
        for idx,shift in enumerate(SHIFTS):
            def derivative(z):
                return (z[idx,2]-z[idx,0])/(2*STEP)
            scans_out.append(dict(seed=seed,budget=budget,model=name,shift_angstrom=shift,
                                  energy_mae=abs(p[idx,1]).mean(),energy_max=abs(p[idx,1]).max(),
                                  direction_force_mae=abs(derivative(p)).mean(),
                                  short_energy_max=abs(s[idx,1]).max(),
                                  short_direction_force_max=abs(derivative(s)).max()))

    with threadpool_limits(limits=4):
        for seed in range(101,106):
            a,b,c=partition(xyz,seed,len(xyz))
            pool=a[np.isin(a,dev)]
            val=np.concatenate((b[np.isin(b,dev)],c[np.isin(c,dev)]))
            pool=pool[exclude_near(sig[pool],sig[val])]
            for budget in (1,10,100):
                count=round(len(pool)*budget/100)
                va=val[:count//5]
                tr=pool[:count-len(va)]
                for name,d,polar,g in (
                    ('PIP',pip,np.zeros_like(prior),np.ones_like(gate)),
                    ('PIP_gated',pip,np.zeros_like(prior),gate),
                    ('PIP_full',np.column_stack((pip,state)),prior,gate),
                ):
                    scaler=StandardScaler().fit(d[tr])
                    def transform(ix):
                        features_scaled=scaler.transform(d[ix])
                        return np.column_stack((features_scaled,np.ones(len(ix))))*g[ix,None]
                    at,av,ae=map(transform,(tr,va,all_indices))
                    label=y[tr]-polar[tr]
                    models=[Ridge(alpha=r,fit_intercept=False).fit(at,label) for r in (.01,.1,1,10,100)]
                    reg=min(models,key=lambda m:np.mean((m.predict(av)+polar[va]-y[va])**2))
                    short=reg.predict(ae)
                    record(seed,budget,name,short+polar[all_indices],short)
                scaled=StandardScaler().fit(eq[tr]).transform(eq)
                f,p,g,t=(torch.as_tensor(v,device=device,dtype=torch.float32) for v in (scaled,prior,gate,y))
                _,head=fit(f[:len(y)],t,p[:len(y)],tr,va,test,gate=g[:len(y)],return_head=True)
                with torch.no_grad():
                    short=(head(f[all_indices]).flatten()*g[all_indices]).cpu().numpy()
                record(seed,budget,'Equiformer_full',short+prior[all_indices],short)
                print(seed,budget,len(tr),len(va),len(test),flush=True)
                write_rows(ROOT/'q_aqua_geometry_ood.csv',rows)
                write_rows(ROOT/'q_aqua_dissociation_scan_paired.csv',scans_out)


if __name__=='__main__':
    main()
