"""q-AQUA paired polarization-state and zero-shot response transfer experiments."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from mobipes.data.datasets import load
from mobipes.data.splits import exclude_near, partition, signature
from mobipes.encoder import encode, make_backbone
from mobipes.experiments.reporting import metrics, write_rows
from mobipes.experiments.training import fit
from mobipes.features import trimer_distances as geometry
from mobipes.model import prepare_response_inputs as prepare
from mobipes.model import response_increment
from mobipes.polarization import (
    GeometryPolarization,
    envelope,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bounded",action="store_true")
    parser.add_argument("--percentages",nargs="+",type=int,choices=(1,5,10,20,25,40,50,60,80,100),default=[1,5,10])
    parser.add_argument("--output-suffix",default="")
    parser.add_argument("--state-only-control",action="store_true")
    parser.add_argument("--feature-ablation",action="store_true")
    parser.add_argument("--final-ablation",action="store_true")
    parser.add_argument("--factorial-complement",action="store_true")
    parser.add_argument("--shuffle-state",action="store_true")
    args=parser.parse_args()
    suffix=("_bounded" if args.bounded else "")+args.output_suffix
    root=Path('results/vpm')
    x2,_=load('q-aqua',2)
    x3,y3=load('q-aqua',3)
    x4,y4=load('q-aqua',4)
    backbone=make_backbone('cuda').eval().requires_grad_(False)
    weights=torch.load(root/'q_aqua_ablation_101_pretrain.pt',map_location='cuda',weights_only=True)
    backbone.load_state_dict(weights['backbone'])
    polar=GeometryPolarization().cuda().double().eval().requires_grad_(False)
    _,prior3,local3=prepare(x3,backbone,polar)
    if not (args.state_only_control or args.feature_ablation or args.final_ablation or args.factorial_complement):
        _,prior4,local4=prepare(x4,backbone,polar)
    x=torch.as_tensor(x3,device='cuda',dtype=torch.float32)
    y=torch.as_tensor(y3,device='cuda',dtype=torch.float32)
    y4=torch.as_tensor(y4,device='cuda',dtype=torch.float32)
    with torch.no_grad():
        latent=torch.cat([encode(backbone,b) for b in x.split(256)])
    base=torch.cat((latent,torch.as_tensor(geometry(x3),device='cuda',dtype=x.dtype)),1)
    # Equal readout width in the direct-state ablation. Site pooling is permutation invariant.
    state=local3[0][:,-3:,-5:]
    state=torch.cat((state.mean(1),state.max(1).values,state.min(1).values),1)
    gate=envelope(x)
    pre,sel,_=partition(x2,101,len(x2))
    seen=signature(x2[np.r_[pre,sel]])
    eligible=np.logical_and.reduce([exclude_near(signature(x3[:,s]),seen)
                                    for s in combinations(range(3),2)])
    eligible4=np.logical_and.reduce([exclude_near(signature(x4[:,s]),seen)
                                     for s in combinations(range(4),2)])
    signature3=signature(x3)
    rows,transfer=[],[]
    for seed in range(101,106):
        train,val,test=partition(x3,seed,len(x3))
        val,test=val[eligible[val]],test[eligible[test]]
        train=train[exclude_near(signature3[train],signature3[np.r_[val,test]])]
        val=val[exclude_near(signature3[val],signature3[test])]
        _,_,test4=partition(x4,seed,len(x4))
        test4=test4[eligible4[test4]]
        for percent in args.percentages:
            budget=round(len(train)*percent/100)
            va=val[:budget//5]
            tr=train[:budget-len(va)]
            seen3=signature3[np.r_[tr,va]]
            keep=np.logical_and.reduce([exclude_near(signature(x4[test4][:,s]),seen3)
                                        for s in combinations(range(4),3)])
            hold=test4[keep]
            record=dict(seed=seed,percent=percent,train=len(tr),validation=len(va),test=len(test))
            if args.factorial_complement:
                variants=("direct_equal_width","direct_state","fixed","direct_gated") if percent in (20,40,60,80) else ("direct_gated",)
            elif args.final_ablation:
                variants=("state","fixed_gated","direct_state_gated","state_with_prior")
            elif args.feature_ablation:
                variants=('field_only','dipole_only','field_dipole_no_inner_product',
                          'direct_state_gated','state_with_prior')
            elif args.state_only_control:
                variants=('direct_state_shuffled',) if args.shuffle_state else ('direct_equal_width','direct_state')
            else:
                variants=('shared',) if args.bounded else ('fixed','fixed_gated','state','shared')
            for variant in variants:
                columns={'field_only':(0,3),'dipole_only':(1,4),
                         'field_dipole_no_inner_product':(0,1,3,4)}
                if variant=="direct_state_shuffled":
                    rng=np.random.default_rng(seed+2000)
                    aux=torch.zeros_like(state)
                    for subset in (tr,va,test):
                        aux[subset]=state[rng.permutation(subset)]
                elif variant in columns:
                    aux=torch.zeros_like(state)
                    indices=[offset+k for offset in (0,5,10) for k in columns[variant]]
                    aux[:,indices]=state[:,indices]
                elif variant in ('state','direct_state','direct_state_gated','state_with_prior'):
                    aux=state
                else:
                    aux=torch.zeros_like(state)
                inputs=torch.cat((base,aux),1)
                inputs=(inputs-inputs[tr].mean(0))/inputs[tr].std(0).clamp_min(1e-5)
                direct=args.state_only_control or variant in (*columns,'direct_state_gated','direct_equal_width','direct_state','direct_gated')
                no_gate=variant in (*columns,'state_with_prior','fixed','direct_equal_width','direct_state') or args.state_only_control
                pred,learned,training=fit(inputs,local3,torch.zeros_like(prior3) if direct else prior3,
                                           torch.ones_like(gate) if no_gate else gate,
                                           y,tr,va,test,seed,variant,args.bounded)
                rows.append(dict(**record,variant=variant,**metrics(pred,y[test]),**training))
                if learned is not None:
                    response,mean,sd=learned
                    with torch.no_grad():
                        values,strength,sign=local4
                        increment=response_increment(response,(values[hold],strength[hold],sign),mean,sd,args.bounded)
                        for name,pred4 in (('fixed',prior4[hold]),('shared',prior4[hold]+increment),
                                          ('zero',torch.zeros_like(prior4[hold]))):
                            transfer.append(dict(seed=seed,percent=percent,train_3b=len(tr),validation_3b=len(va),
                                                 train_4b=0,test=len(hold),variant=name,**metrics(pred4,y4[hold])))
            write_rows(root/f'q_aqua_mobiresponse{suffix}_3b.csv',rows)
            if transfer:
                write_rows(root/f'q_aqua_mobiresponse{suffix}_4b.csv',transfer)
            print(seed,percent,[(r['variant'],round(r['mae'],4)) for r in rows[-len(variants):]],
                  [(r['variant'],round(r['mae'],4)) for r in transfer[-3:]],flush=True)


if __name__=='__main__':
    main()
