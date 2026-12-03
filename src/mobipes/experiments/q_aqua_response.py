"""Five paired q-AQUA splits with label-accounted response-basis adaptation."""
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, jacfwd

from mobipes.data.datasets import load
from mobipes.data.splits import exclude_near, partition, signature
from mobipes.experiments.q_aqua_paired import fit
from mobipes.experiments.reporting import write_rows
from mobipes.polarization import (
    GeometryPolarization,
    envelope,
    fit_coefficients,
    mobius,
)


def smooth_features(x):
    """Permutation-invariant sum of smooth intramolecular and cross-site features."""
    n, k = x.shape[:2]
    pos = x.reshape(n,k*3,3)
    i,j = torch.triu_indices(k*3,k*3,1,device=x.device)
    radii = ((pos[:,i]-pos[:,j]).square().sum(-1)+1e-12).sqrt()
    centers = x.new_tensor([.95,1.55,2.,2.7,3.3,4.,5.,6.,8.,10.])
    radial = torch.exp(-2*(radii[:,:,None]-centers).square())
    channel = (i%3 != 0).long()+(j%3 != 0).long()+3*(i//3==j//3)
    return (radial[:,:,None,:]*(channel[None,:,None,None]==torch.arange(6,device=x.device)[None,None,:,None])).sum(1).flatten(1)


def response(model, x):
    base = torch.cat((model.local.weight.detach().flatten(),model.local.bias.detach(),model.damping.detach().reshape(1))).double()
    def increment(theta, coordinates):
        params = {'local.weight':theta[:2].reshape(1,2),'local.bias':theta[2:3],'damping':theta[3]}
        return mobius(lambda s: functional_call(model,params,(coordinates[:,s],)),3)
    with torch.no_grad():
        prior = torch.cat([increment(base,chunk) for chunk in x.split(1024)])
        gradient = torch.cat([jacfwd(increment,argnums=0)(base,chunk) for chunk in x.split(512)])
    return prior,gradient,increment,base


def run(seed,x2,y2,x3,y3,s2,s3):
    torch.manual_seed(seed)
    train3,val3,test3 = partition(x3,seed,len(x3))
    # Keep held-out trimer geometries fixed and purge near neighbors from the development pools.
    train3 = train3[exclude_near(s3[train3],s3[np.r_[val3,test3]])]
    val3 = val3[exclude_near(s3[val3],s3[test3])]
    tr2,va2,te2 = partition(x2,seed,len(x2))
    tr2 = tr2[exclude_near(s2[tr2],s2[np.r_[va2,te2]])]
    va2 = va2[exclude_near(s2[va2],s2[te2])]
    held3 = x3[np.r_[val3,test3]]
    pairs = np.concatenate([signature(held3[:,s]) for s in combinations(range(3),2)])
    good = exclude_near(s2,pairs)
    purged = int((~good[np.r_[tr2,va2]]).sum())
    tr2,va2 = tr2[good[tr2]],va2[good[va2]]
    device='cuda'
    x2d = torch.as_tensor(x2,device=device,dtype=torch.float64)
    x3d = torch.as_tensor(x3,device=device,dtype=torch.float64)
    pair_target = torch.as_tensor(y2,device=device,dtype=torch.float64)
    target = torch.as_tensor(y3,device=device,dtype=torch.float64)
    pair_feature = smooth_features(x2d)
    mean,sd = pair_feature[tr2].mean(0),pair_feature[tr2].std(0).clamp_min(1e-5)
    norm_pair = (pair_feature-mean)/sd
    physical = GeometryPolarization().to(device).double()
    fixed = GeometryPolarization().to(device).double().requires_grad_(False)
    basis = nn.Sequential(nn.Linear(60,48),nn.SiLU(),nn.Linear(48,4),nn.SiLU()).to(device).double()
    initial = {k:v.detach().clone() for k,v in basis.state_dict().items()}
    head = nn.Linear(4,1).to(device).double()
    opt = torch.optim.AdamW([*(p for p in physical.parameters() if p.requires_grad),*basis.parameters(),*head.parameters()],lr=.003)
    gate2 = envelope(x2d)
    def pair(index,coords=None):
        if coords is None:
            return physical(x2d[index])+head(basis(norm_pair[index])).flatten()*gate2[index]
        return physical(coords)+head(basis((smooth_features(coords)-mean)/sd)).flatten()*envelope(coords)
    best = float('inf')
    rng = np.random.default_rng(seed)
    for epoch in range(1,101):
        for batch in np.array_split(rng.permutation(tr2), (len(tr2)+2047)//2048):
            loss = nn.functional.smooth_l1_loss(pair(batch),pair_target[batch])
            loss += .01*(physical.local.weight.square().sum()+physical.local.bias.square().sum()+physical.damping.square())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            score = float((pair(va2)-pair_target[va2]).abs().mean())
        if score < best:
            best,best_epoch = score,epoch
            state = [{k:v.detach().clone() for k,v in m.state_dict().items()} for m in (physical,basis,head)]
        if epoch-best_epoch>=20:
            break
    for module,weight in zip((physical,basis,head),state):
        module.load_state_dict(weight)
        module.requires_grad_(False)
    probe=x2d[te2[:128]].detach().requires_grad_()
    energy=pair(te2[:128],probe)
    before=energy.detach(),torch.autograd.grad(energy.sum(),probe)[0]
    fixed_prior,fixed_jac,_,_=response(fixed,x3d)
    learned_prior,jac,increment,base=response(physical,x3d)
    raw = {s:(smooth_features(x3d[:,s])-mean)/sd for k in (1,2,3) for s in combinations(range(3),k)}
    with torch.no_grad():
        learned_basis=mobius(lambda s:basis(raw[s]),3)
        basis.load_state_dict(initial)
        random_basis=mobius(lambda s:basis(raw[s]),3)
        basis.load_state_dict(state[1])
    gate=envelope(x3d)
    audit=dict(seed=seed,dimer_purged=purged,dimer_train=len(tr2),trimer_train=len(train3),
               trimer_validation=len(val3),trimer_test=len(test3),dimer_best_epoch=best_epoch,dimer_epochs=epoch)
    held_target=target[test3]
    held_variance=(held_target-held_target.mean()).square().sum()
    for label,prior in (("fixed",fixed_prior),("learned",learned_prior)):
        audit[f"zero_label_r2_{label}"]=float(1-(prior[test3]-held_target).square().sum()/held_variance)
    mlp_features=smooth_features(x3d).float()
    rows=[]
    for percent in (1,5,10):
        budget=round(len(train3)*percent/100)
        validation=max(1,budget//5)
        tr,va=train3[:budget-validation],val3[:validation]
        common=dict(seed=seed,percent=percent,total_labels=len(tr)+len(va),train=len(tr),validation=len(va),test=len(test3))
        for name,feature,prior in [('random',random_basis,learned_prior),('learned',learned_basis,learned_prior),
                                   ('response',jac,learned_prior),('response_fixed',fixed_jac,fixed_prior)]:
            scale=feature[tr].square().mean(0).sqrt().clamp_min(1e-8)
            design=feature/scale*gate[:,None]
            residual=target-prior
            coeff=min((fit_coefficients(design[tr],residual[tr],r) for r in (.01,.1,1.,10.,100.)),
                      key=lambda w:float((design[va]@w-residual[va]).square().mean()))
            truth=target[test3]
            err=design[test3]@coeff-residual[test3]
            rows.append(dict(**common,variant=name,mae=float(err.abs().mean()),rmse=float(err.square().mean().sqrt()),
                             r2=float(1-err.square().sum()/(truth-truth.mean()).square().sum())))
            if name=='response' and percent==10:
                for shift in (0,10,20,100):
                    far=x3d[test3[:64]].clone()
                    far[:,2,:,0]+=shift
                    far.requires_grad_()
                    phi=jacfwd(increment,argnums=0)(base,far)
                    energy=increment(base,far)+(phi/scale@coeff)*envelope(far)
                    force=torch.autograd.grad(energy.sum(),far)[0]
                    audit[f'energy_max_{shift}']=float(energy.detach().abs().max())
                    audit[f'force_max_{shift}']=float(force.abs().max())
                eps=1e-4
                direction=torch.eye(4,device=device,dtype=base.dtype)[0]
                probe_xyz=x3d[test3[:64]]
                numerical=(increment(base+eps*direction,probe_xyz)-increment(base-eps*direction,probe_xyz))/(2*eps)
                audit['jacobian_max_error']=float((numerical-jac[test3[:64],0]).abs().max())
        inputs=(mlp_features-mlp_features[tr].mean(0))/mlp_features[tr].std(0).clamp_min(1e-5)
        scores=fit(inputs,target.float(),fixed_prior.float(),tr,va,test3,gate=gate.float())
        rows.append(dict(**common,variant='fixed_polarization_mlp',mae=scores['mae'],rmse=scores['rmse'],r2=scores['r2']))
    energy=pair(te2[:128],probe)
    after=energy.detach(),torch.autograd.grad(energy.sum(),probe)[0]
    audit['dimer_energy_drift']=float((before[0]-after[0]).abs().max())
    audit['dimer_force_drift']=float((before[1]-after[1]).abs().max())
    return rows,audit


def main():
    x2,y2=load('q-aqua',2)
    x3,y3=load('q-aqua',3)
    signatures=(signature(x2),signature(x3))
    results,audits=[],[]
    root=Path('results/vpm')
    for seed in (101,102,103,104,105):
        rows,audit=run(seed,x2,y2,x3,y3,*signatures)
        results.extend(rows)
        audits.append(audit)
        write_rows(root/'q_aqua_response_budget_controlled.csv',results)
        write_rows(root/'q_aqua_response_audit_controlled.csv',audits)
        print(seed,[(r['percent'],r['variant'],round(r['r2'],4)) for r in rows],flush=True)


if __name__=='__main__':
    main()
