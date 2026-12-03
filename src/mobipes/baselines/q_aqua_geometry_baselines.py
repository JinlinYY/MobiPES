"""Evaluate target-order baselines on the q-AQUA geometry holdouts."""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from xgboost import XGBRegressor

from mobipes.baselines.water_target_baselines import features
from mobipes.baselines.water_target_neural import predictor
from mobipes.data.datasets import load
from mobipes.data.splits import exclude_near, partition, signature
from mobipes.experiments.reporting import write_rows

ROOT=Path('results/vpm')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=('XGBoost','PaiNN','MACE_OFF23_last','NequIP'))
    args=parser.parse_args()
    xyz,y=load('q-aqua',3)
    x2,_=load('q-aqua',2)
    a,b,_=partition(x2,101,len(x2))
    seen=signature(x2[np.r_[a,b]])
    sig=signature(xyz)
    oo=np.stack([np.linalg.norm(xyz[:,i,0]-xyz[:,j,0],axis=1)
                 for i,j in combinations(range(3),2)],axis=1)
    if args.model=='XGBoost':
        design=features(xyz,False)
    else:
        fit=predictor(args.model,xyz,y)
    source={}
    for file in ('q_aqua_geometry_ood.csv','q_aqua_additional_geometry_splits.csv','q_aqua_geometry_middle.csv'):
        with (ROOT/file).open(newline='') as f:
            for row in csv.DictReader(f):
                if row['model']=='PIP' and row.get('band','all')=='all':
                    source[row.get('split','extended'),int(row['seed']),int(row['budget'])]=row
    out=ROOT/f'q_aqua_geometry_baselines_{args.model}.csv'
    rows=[]
    if out.exists():
        with out.open(newline='') as f:
            rows=list(csv.DictReader(f))
    done={(r['split'],int(r['seed']),int(r['budget'])) for r in rows}
    for name,score in (('extended',oo.max(1)),('close_contact',-oo.min(1)),('uneven',oo.max(1)-oo.min(1))):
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
            for budget in ((1,5,20,40) if args.model=="NequIP" else (1,5,10,20,40,100)):
                key=name,seed,budget
                if key in done:
                    continue
                n=round(len(pool)*budget/100)
                va=val[:n//5]
                tr=pool[:n-len(va)]
                reference=source[key]
                assert len(test)==int(reference.get('test',reference.get('n')))
                if 'train' in reference:
                    assert (len(tr),len(va))==(int(reference['train']),int(reference['validation']))
                if args.model=='XGBoost':
                    candidates=[]
                    for depth in (2,4,6):
                        model=XGBRegressor(max_depth=depth,n_estimators=1200,learning_rate=.05,
                                           tree_method='hist',n_jobs=4,random_state=seed,early_stopping_rounds=50)
                        model.fit(design[tr],y[tr],eval_set=[(design[va],y[va])],verbose=False)
                        candidates.append(model)
                    pred=min(candidates,key=lambda m:m.best_score).predict(design[test])
                else:
                    pred=fit(tr,va,test,seed)
                err=pred-y[test]
                rows.append(dict(split=name,model=args.model,seed=seed,budget=budget,train=len(tr),
                                 validation=len(va),test=len(test),mae=np.abs(err).mean(),
                                 rmse=np.sqrt((err**2).mean()),
                                 r2=1-(err**2).sum()/((y[test]-y[test].mean())**2).sum()))
                write_rows(out,rows)
            print(args.model,name,seed,flush=True)


if __name__=='__main__':
    main()
