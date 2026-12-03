"""Scratch training of PaiNN and the official MACE architecture."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


class PaiNN(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.embed=nn.Embedding(2,width)
        self.context=nn.ModuleList(nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,3*width)) for _ in range(2))
        self.filters=nn.ModuleList(nn.Linear(16,3*width) for _ in range(2))
        self.mix=nn.ModuleList(nn.Linear(width,2*width,bias=False) for _ in range(2))
        self.update=nn.ModuleList(nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,3*width)) for _ in range(2))
        self.head=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))

    def forward(self,x):
        atoms=x.shape[1]
        displacement=x[:,None]-x[:,:,None]
        distance=displacement.norm(dim=-1)
        direction=displacement/distance.clamp_min(1e-7)[...,None]
        rbf=torch.exp(-2*(distance[...,None]-torch.linspace(0,8,16,device=x.device)).square())
        cutoff=(.5+.5*torch.cos(torch.pi*distance.clamp(max=8)/8))*(distance>0)
        scalar=self.embed((torch.arange(atoms,device=x.device)%3==0).long()).expand(len(x),-1,-1)
        vector=scalar.new_zeros(len(x),atoms,3,scalar.shape[-1])
        for context,radial,mix,update in zip(self.context,self.filters,self.mix,self.update):
            a,b,c=(context(scalar)[:,None]*radial(rbf)*cutoff[...,None]).chunk(3,dim=-1)
            scalar=scalar+a.sum(2)
            vector=vector+(direction[...,None]*b[...,None,:]+vector[:,None]*c[...,None,:]).sum(2)
            u,v=mix(vector).chunk(2,dim=-1)
            a,b,c=update(torch.cat((scalar,(v.square().sum(2)+1e-8).sqrt()),dim=-1)).chunk(3,dim=-1)
            scalar=scalar+a+b*(u*v).sum(2)
            vector=vector+u*c[:,:,None]
        return self.head(scalar).sum(1).flatten()


def mace_batch(x, atomic_numbers=(1,8)):
    batch,n,_=x.shape
    device=x.device
    i,j=torch.where(~torch.eye(n,device=device,dtype=torch.bool))
    edges=(torch.stack((i,j))[:,None,:]+torch.arange(batch,device=device)[None,:,None]*n).reshape(2,-1)
    kinds=list(atomic_numbers)
    oxygen=torch.arange(n,device=device)%3==0
    species=torch.where(oxygen,kinds.index(8),kinds.index(1))
    return dict(positions=x.reshape(-1,3),node_attrs=nn.functional.one_hot(species,len(kinds)).repeat(batch,1).to(x.dtype),
                cell=x.new_zeros(batch,3,3),edge_index=edges,shifts=x.new_zeros(edges.shape[1],3),
                batch=torch.arange(batch,device=device).repeat_interleave(n),
                ptr=torch.arange(batch+1,device=device)*n)


class OfficialMACE(nn.Module):
    def __init__(self):
        super().__init__()
        sys.path.insert(0,str(Path('.baseline_deps').resolve()))
        from e3nn import o3
        from mace import modules
        interaction=modules.RealAgnosticResidualInteractionBlock
        self.network=modules.MACE(r_max=8.,num_bessel=8,num_polynomial_cutoff=5,max_ell=2,
                                  interaction_cls=interaction,interaction_cls_first=interaction,
                                  num_interactions=2,num_elements=2,hidden_irreps=o3.Irreps('16x0e + 16x1o'),
                                  MLP_irreps=o3.Irreps('16x0e'),atomic_energies=np.zeros((1,2)),
                                  avg_num_neighbors=8.,atomic_numbers=[1,8],correlation=2,gate=nn.functional.silu)

    def forward(self,x):
        return self.network(mace_batch(x),training=self.training,compute_force=False)['energy']


def pretrained_last_layer(x,y):
    """Fit only the official final scalar readout and a target centering offset."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    sys.path.insert(0,str(Path('.baseline_deps').resolve()))
    model_path=Path('.baseline_deps/MACE-OFF23_small.download.model')
    if not model_path.exists() or model_path.stat().st_size<7_000_000:
        model_path=Path('.baseline_deps/MACE-OFF23_small.model')
    model=torch.load(model_path,map_location='cuda',weights_only=False).float().eval().requires_grad_(False)
    last=model.readouts[-1].linear_2
    captured=[]
    hook=last.register_forward_pre_hook(lambda _module,args:captured.append(args[0].detach()))
    features=[]
    try:
        with torch.no_grad():
            for batch in x.split(128):
                captured.clear()
                model(mace_batch(batch,model.atomic_numbers.tolist()),compute_force=False)
                if len(captured)!=1:
                    raise RuntimeError('Expected one call to the final official scalar layer')
                features.append(captured[0].reshape(len(batch),batch.shape[1],-1).sum(1).cpu())
    finally:
        hook.remove()
    design=torch.cat(features).double().numpy()
    target=y.cpu().numpy()

    def fit(tr,va,te,seed):
        scale=StandardScaler().fit(design[tr])
        a,b,c=(scale.transform(design[idx]) for idx in (tr,va,te))
        candidates=[Ridge(alpha=r).fit(a,target[tr]) for r in (.01,.1,1,10,100)]
        return min(candidates,key=lambda m:np.mean((m.predict(b)-target[va])**2)).predict(c)
    return fit

class OfficialNequIP(nn.Module):
    def __init__(self):
        super().__init__()
        sys.path.insert(0, str(Path('.official_baselines').resolve()))
        from nequip.model import EnergyModel, SimpleIrrepsConfig
        config=dict(r_max=8.,num_types=2,type_names=['H','O'],num_layers=2,
                    l_max=1,parity=True,num_features=16,avg_num_neighbors=8.,
                    num_basis=8,invariant_layers=2,invariant_neurons=32)
        SimpleIrrepsConfig(config)
        self.network=EnergyModel(config,initialize=False)

    def forward(self,x):
        batch=mace_batch(x)
        xyz=batch['positions']
        edges=batch['edge_index']
        edges=edges[:,(xyz[edges[0]]-xyz[edges[1]]).norm(dim=-1)<8.]
        return self.network(dict(pos=xyz,edge_index=edges,batch=batch['batch'],ptr=batch['ptr'],
                                 atom_types=batch['node_attrs'].argmax(dim=1,keepdim=True)))['total_energy'].flatten()


def predictor(name,xyz,y):
    x=torch.as_tensor(xyz,device='cuda',dtype=torch.float32).flatten(1,2)
    y=torch.as_tensor(y,device='cuda',dtype=torch.float32)
    if name=='MACE_OFF23_last':
        return pretrained_last_layer(x,y)
    def fit(tr,va,te,seed):
        torch.manual_seed(seed)
        model={'PaiNN':PaiNN,'MACE':OfficialMACE,'NequIP':OfficialNequIP}[name]().cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        center,scale=y[tr].mean(),y[tr].std().clamp_min(1e-7)
        target=(y-center)/scale
        tr=torch.as_tensor(tr,device=x.device)
        batch_size=128
        best=float('inf')
        for epoch in range(1,101):
            model.train()
            for idx in tr[torch.randperm(len(tr),device=x.device)].split(batch_size):
                loss=(model(x[idx])-target[idx]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                val=torch.cat([model(x[idx]) for idx in np.array_split(va, max(1,(len(va)+batch_size-1)//batch_size))])
                score=float((val-target[va]).square().mean())
            if score<best:
                best,best_epoch=score,epoch
                saved={k:v.detach().clone() for k,v in model.state_dict().items()}
            if epoch-best_epoch>=20:
                break
        model.load_state_dict(saved)
        with torch.no_grad():
            predictions=torch.cat([model(b) for b in x[te].split(batch_size)])
        return (predictions*scale+center).cpu().numpy()
    return fit
