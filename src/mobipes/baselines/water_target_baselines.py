"""Target-order-only baselines on the paired water-cluster splits."""
import argparse
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from mobipes.data.datasets import load, mbgdml_water
from mobipes.data.splits import exclude_near, parent_partition, partition, signature
from mobipes.experiments.reporting import write_rows

ROOT = Path('results/vpm')
BUDGETS = (1,5,10,20,40,60,80,100)


def permutations_of_atoms(order):
    return np.array([[3*m+i for m,flip in zip(ms,fs)
                      for i in ((0,2,1) if flip else (0,1,2))]
                     for ms in permutations(range(order)) for fs in product((False,True), repeat=order)])


def features(x, pip):
    order=x.shape[1]
    xyz=x.reshape(len(x),-1,3)
    i,j=np.triu_indices(order*3,1)
    d=np.linalg.norm(xyz[:,i]-xyz[:,j],axis=-1)
    lookup=np.zeros((order*3,order*3),dtype=int)
    lookup[i,j]=lookup[j,i]=np.arange(len(i))
    perm=permutations_of_atoms(order)
    edges=lookup[perm[:,i],perm[:,j]]
    if not pip:
        best=d.copy()
        rows=np.arange(len(x))
        for e in edges:
            candidate=d[:,e]
            first=(candidate!=best).argmax(1)
            take=candidate[rows,first]<best[rows,first]
            best[take]=candidate[take]
        return best
    result=[]
    for decay in (.35,.7,1.4):
        u=np.exp(-decay*d)
        for degree in (1,2,3):
            seen=set()
            for monomial in __import__('itertools').combinations_with_replacement(range(len(i)),degree):
                if monomial in seen:
                    continue
                orbit=np.unique(np.sort(edges[:,monomial],axis=1),axis=0)
                seen.update(map(tuple,orbit))
                result.append(u[:,orbit].prod(axis=2).mean(axis=1))
    return np.column_stack(result)


def dataset(task):
    if task=='mb':
        x,y,_,groups=mbgdml_water(3)
        return x,y,lambda seed:parent_partition(groups,seed,len(x))
    order=3 if task=='q3' else 4
    x,y=load('q-aqua',order)
    x2,_=load('q-aqua',2)
    pre,sel,_=partition(x2,101,len(x2))
    seen=signature(x2[np.r_[pre,sel]])
    signatures=signature(x)
    eligible=np.logical_and.reduce([exclude_near(signature(x[:,s]),seen) for s in combinations(range(order),2)])
    def split(seed):
        tr,va,te=partition(x,seed,len(x))
        va,te=va[eligible[va]],te[eligible[te]]
        tr=tr[exclude_near(signatures[tr],signatures[np.r_[va,te]])]
        va=va[exclude_near(signatures[va],signatures[te])]
        return tr,va,te
    return x,y,split


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=['XGBoost','PIP','PaiNN','MACE','MACE_OFF23_last','NequIP'])
    parser.add_argument("--task",choices=["q3","q4","mb"])
    parser.add_argument('--polar-prior',action='store_true')
    args=parser.parse_args()
    if args.polar_prior and (args.model!='PIP' or args.task!='q3'):
        parser.error('--polar-prior requires PIP --task q3')
    for task in ([args.task] if args.task else ('q4','mb')):
        x,y,split=dataset(task)
        rows=[]
        prior=np.zeros_like(y)
        if args.polar_prior:
            import torch

            from mobipes.polarization import GeometryPolarization, mobius
            polar=GeometryPolarization().cuda().double().eval()
            with torch.no_grad():
                xyz=torch.as_tensor(x,device="cuda",dtype=torch.float64)
                prior=torch.cat([mobius(lambda subset:polar(batch[:,subset]),3)
                                 for batch in xyz.split(1024)]).cpu().numpy()
        label=y-prior
        name=args.model+"_polar" if args.polar_prior else args.model
        if args.model in ('XGBoost','PIP'):
            design=features(x,args.model=='PIP')
            print(task,name,design.shape,flush=True)
        else:
            from mobipes.baselines.water_target_neural import predictor
            model_fit=predictor(args.model,x,y)
        for seed in range(101,106):
            train,val,test=split(seed)
            for budget in ((1,5,20,40) if args.model=="NequIP" else BUDGETS):
                n=round(len(train)*budget/100)
                va=val[:n//5]
                tr=train[:n-len(va)]
                if args.model=='XGBoost':
                    candidates=[]
                    for depth in (2,4,6):
                        m=XGBRegressor(max_depth=depth,n_estimators=1200,learning_rate=.05,
                                       tree_method='hist',n_jobs=4,random_state=seed,early_stopping_rounds=50)
                        m.fit(design[tr],y[tr],eval_set=[(design[va],y[va])],verbose=False)
                        candidates.append(m)
                    pred=min(candidates,key=lambda m:m.best_score).predict(design[test])
                elif args.model=='PIP':
                    transform=StandardScaler().fit(design[tr])
                    a,b,c=(transform.transform(design[idx]) for idx in (tr,va,test))
                    candidates=[Ridge(alpha=alpha).fit(a,label[tr]) for alpha in (.01,.1,1,10,100)]
                    pred=min(candidates,key=lambda m:np.mean((m.predict(b)-label[va])**2)).predict(c)+prior[test]
                else:
                    pred=model_fit(tr,va,test,seed)
                truth=y[test]
                err=pred-truth
                rows.append(dict(task=task,model=name,seed=seed,percent=budget,train=len(tr),validation=len(va),
                                 test=len(test),mae=np.abs(err).mean(),rmse=np.sqrt((err**2).mean()),
                                 r2=1-(err**2).sum()/((truth-truth.mean())**2).sum()))
                write_rows(ROOT/f'water_target_{task}_{name}.csv',rows)
            print(task,args.model,seed,flush=True)


if __name__=='__main__':
    main()
