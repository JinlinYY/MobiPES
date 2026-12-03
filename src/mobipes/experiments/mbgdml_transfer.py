"""mbGDML water 2B-to-3B comparison with parent-frame splits."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mobipes.data.datasets import mbgdml_water
from mobipes.data.splits import parent_partition
from mobipes.encoder import encode, make_backbone
from mobipes.experiments.reporting import metrics, write_rows
from mobipes.experiments.training import fit
from mobipes.features import trimer_distances as geometry
from mobipes.polarization import GeometryPolarization, envelope, mobius


def main():
    root = Path('results/vpm')
    device = 'cuda'
    x2,y2,_,g2 = mbgdml_water(2)
    x3,y3,_,g3 = mbgdml_water(3)
    pos2 = torch.as_tensor(x2,device=device,dtype=torch.float32)
    pos3 = torch.as_tensor(x3,device=device,dtype=torch.float32)
    y2 = torch.as_tensor(y2,device=device,dtype=torch.float32)
    y3 = torch.as_tensor(y3,device=device,dtype=torch.float32)
    encoder = make_backbone(device).eval().requires_grad_(False)
    encoder.load_state_dict(torch.load(root/'q_aqua_ablation_101_pretrain.pt',
                                      map_location=device,weights_only=True)['backbone'])
    polar = GeometryPolarization().cuda().double().eval().requires_grad_(False)
    with torch.no_grad():
        z2,z3 = (torch.cat([encode(encoder,b) for b in pos.split(256)]) for pos in (pos2,pos3))
        prior = mobius(lambda s:polar(pos3[:,s].double()),3).float()
        field,dipole = (v.float() for v in polar.state(pos3.double()))
        bisector = (pos3[:,:,1:]-pos3[:,:,:1]).sum(2)
        bisector = bisector / bisector.norm(dim=-1,keepdim=True).clamp_min(1e-7)
        sites = torch.stack((field.square().sum(-1),dipole.square().sum(-1),
                             (field*dipole).sum(-1),(field*bisector).sum(-1),
                             (dipole*bisector).sum(-1)),dim=-1)
        state = torch.cat((sites.mean(1),sites.max(1).values,sites.min(1).values),1)
        gate = envelope(pos3,8.,12.)
    distances = torch.as_tensor(geometry(x3),device=device,dtype=torch.float32)
    rows=[]
    for seed in range(101,106):
        torch.manual_seed(seed)
        tr2,va2,te2=parent_partition(g2,seed,len(x2))
        tr3,va3,te3=parent_partition(g3,seed,len(x3))
        assert not (set(map(tuple,g2[tr2])) & set(map(tuple,g3[np.r_[va3,te3]])))
        assert not (set(map(tuple,g2[va2])) & set(map(tuple,g3[te3])))
        mu,sd=z2[tr2].mean(0),z2[tr2].std(0).clamp_min(1e-5)
        normalized=(z2-mu)/sd
        adapter=nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU()).cuda()
        readout=nn.Linear(32,1).cuda()
        opt=torch.optim.AdamW([*adapter.parameters(),*readout.parameters()],lr=.001)
        best=float('inf')
        for epoch in range(1,101):
            for batch in torch.as_tensor(tr2,device=device)[torch.randperm(len(tr2),device=device)].split(256):
                loss=(readout(adapter(normalized[batch])).flatten()-y2[batch]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                error=float((readout(adapter(normalized[va2])).flatten()-y2[va2]).square().mean())
            if error<best:
                best,best_epoch=error,epoch
                weights=[{k:v.detach().clone() for k,v in m.state_dict().items()} for m in (adapter,readout)]
            if epoch-best_epoch>=20:
                break
        for model,weight in zip((adapter,readout),weights):
            model.load_state_dict(weight)
            model.eval().requires_grad_(False)
        with torch.no_grad():
            latent=adapter((z3-mu)/sd)
            dimer_mae=float((readout(adapter(normalized[te2])).flatten()-y2[te2]).abs().mean())
        for percent in (1,5,10,20,40,60,80,100):
            n=round(len(tr3)*percent/100)
            val=va3[:n//5]
            train=tr3[:n-len(val)]
            for variant in ('off','full'):
                active=variant=='full'
                features=torch.cat((latent,distances,state if active else torch.zeros_like(state)),1)
                features=(features-features[train].mean(0))/features[train].std(0).clamp_min(1e-5)
                pred,_,info=fit(features,None,prior if active else torch.zeros_like(prior),
                                gate if active else torch.ones_like(gate),y3,train,val,te3,seed,'state')
                rows.append(dict(seed=seed,percent=percent,variant=variant,train=len(train),
                                 validation=len(val),test=len(te3),dimer_test_mae=dimer_mae,
                                 dimer_train=len(tr2),dimer_best_epoch=best_epoch,
                                 **metrics(pred,y3[te3]),**info))
            write_rows(root/'mbgdml_water_two_to_three.csv',rows)
            print(seed,percent,[(r['variant'],round(r['r2'],4)) for r in rows[-2:]],flush=True)


if __name__=='__main__':
    main()
