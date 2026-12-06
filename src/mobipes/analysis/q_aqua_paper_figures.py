"""Make the q-AQUA mechanistic and representative-case paper figures."""
import subprocess
from itertools import combinations, permutations, product
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import TwoSlopeNorm

from mobipes.data.datasets import load
from mobipes.data.splits import exclude_near, partition, signature
from mobipes.encoder import encode, make_backbone
from mobipes.experiments.training import fit
from mobipes.features import hydrogen_bonds
from mobipes.polarization import GeometryPolarization, envelope, mobius

OUT=Path('results/figure_reproduction')
BLUE,ORANGE,GRAY='#2166A5','#B95720','#48505B'
TEAL, MINT, GOLD = '#007F71', '#79AFA7', '#CA8A28'
ENERGY_COLORS = matplotlib.colors.LinearSegmentedColormap.from_list(
    'energy', ['#174879', '#93B9D6', '#FAF9F6', '#E6AF8F', '#963D25'])
plt.rcParams.update({'font.family':'Arial','font.size':11,'axes.titlesize':12,'mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic','mathtext.bf':'Arial:bold','mathtext.cal':'Arial','mathtext.sf':'Arial','mathtext.tt':'Arial','mathtext.fallback':None,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'svg.fonttype':'none','figure.dpi':115})


def distance(x):
    pos=x.flatten(1,2)
    d=torch.cdist(pos,pos)
    i,j=torch.triu_indices(9,9,1,device=x.device)
    orders=torch.tensor([[3*m+a for m,h in zip(p,flip) for a in ((0,2,1) if h else (0,1,2))]
                         for p in permutations(range(3)) for flip in product((0,1),repeat=3)],device=x.device)
    pairs=d[:,orders[:,i],orders[:,j]]
    # Lexicographic selection is discrete. The selected distances retain their coordinate gradients.
    pick=torch.zeros(len(x),dtype=torch.long,device=x.device)
    rows=torch.arange(len(x),device=x.device)
    with torch.no_grad():
        for k in range(1,len(orders)):
            new,old=pairs[:,k],pairs[rows,pick]
            first=(new!=old).long().argmax(1)
            pick=torch.where(new[rows,first]<old[rows,first],k,pick)
    return pairs[rows,pick]


def fit_trimer_model():
    x2,_=load('q-aqua',2)
    xx,yy=load('q-aqua',3)
    tr,va,te=partition(xx,101,len(xx))
    a,b,_=partition(x2,101,len(x2))
    seen=signature(x2[np.r_[a,b]])
    eligible=np.logical_and.reduce([exclude_near(signature(xx[:,s]),seen) for s in combinations(range(3),2)])
    va,te=va[eligible[va]],te[eligible[te]]
    sig=signature(xx)
    tr=tr[exclude_near(sig[tr],sig[np.r_[va,te]])]
    va=va[exclude_near(sig[va],sig[te])]
    budget=round(.10*len(tr))
    va=va[:budget//5]
    tr=tr[:budget-len(va)]
    x=torch.as_tensor(xx,device='cuda',dtype=torch.float32)
    y=torch.as_tensor(yy,device='cuda',dtype=torch.float32)
    backbone=make_backbone('cuda').eval().requires_grad_(False)
    backbone.load_state_dict(torch.load('results/q_aqua_ablation_101_pretrain.pt',map_location='cuda',weights_only=True)['backbone'])
    polar=GeometryPolarization().cuda().double().eval().requires_grad_(False)

    def features(q):
        e,mu=polar.state(q.double())
        e,mu=e.float(),mu.float()
        axis=(q[:,:,1:]-q[:,:,:1]).sum(2)
        axis=axis/axis.norm(dim=-1,keepdim=True).clamp_min(1e-7)
        u=torch.stack((e.square().sum(-1),mu.square().sum(-1),(e*mu).sum(-1),
                       (e*axis).sum(-1),(mu*axis).sum(-1)),dim=-1)
        pooled=torch.cat((u.mean(1),u.amax(1),u.amin(1)),dim=1)
        return torch.cat((encode(backbone,q),distance(q),pooled),dim=1),e,mu,u

    def physical(q):
        return mobius(lambda s:polar(q[:,s].double()),3).float()

    @torch.no_grad()
    def collect(q):
        return [torch.cat(v) for v in zip(*[features(b) for b in q.split(256)])]

    feat,e,mu,u=collect(x)
    with torch.no_grad():
        prior=physical(x)
        gate=envelope(x)
    heads={}
    predictions={}
    for name in ('direct','no_state','ungated','full'):
        f=feat.clone()
        if name in ('direct','no_state'):
            f[:,-15:]=0
        m,sd=f[tr].mean(0),f[tr].std(0).clamp_min(1e-5)
        use_gate=gate if name in ('full','no_state') else torch.ones_like(gate)
        p=prior if name!='direct' else torch.zeros_like(prior)
        pred,head,_=fit((f-m)/sd,y,p,use_gate,y,tr,va,te,101,'state',return_head=True)
        heads[name]=(head.eval().requires_grad_(False),m,sd)
        predictions[name]=pred.detach().cpu().numpy()

    def model(q):
        f,*_=features(q)
        p=physical(q)
        short={}
        for name in ('direct','ungated','full'):
            head,m,sd=heads[name]
            z=f if name!='direct' else torch.cat((f[:,:-15],torch.zeros_like(f[:,-15:])),1)
            short[name]=head((z-m)/sd).flatten()
        return torch.stack((p,short['direct'],p+short['ungated'],p+envelope(q)*short['full'],
                            envelope(q)*short['full']),dim=1)

    return model, x, yy, te, mu, u, e, prior, predictions, polar, features, physical, heads


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    model, x, yy, te, mu, u, e, prior, predictions, polar, features, physical, heads = fit_trimer_model()
    xt=x[te]
    response=mu[te].clone().double()
    with torch.no_grad():
        for s in combinations(range(3),2):
            response[:,s]-=polar.state(xt[:,s].double())[1]
    oo=(xt[:,[0,0,1],0]-xt[:,[1,2,2],0]).norm(dim=-1).cpu().numpy()
    field=e[te].norm(dim=-1).mean(1).cpu().numpy()
    orientation=(u[te,:,3]/e[te].norm(dim=-1).clamp_min(1e-9)).mean(1).cpu().numpy()
    ref=yy[te]
    p=prior[te].cpu().numpy()
    dip=response.norm(dim=-1).mean(1).cpu().numpy()
    delta=np.abs(ref-predictions['no_state'])-np.abs(ref-predictions['full'])
    o=oo.min(1)
    span=oo.max(1)
    stats=pd.DataFrame(dict(id=te,reference=ref,prior=p,reference_residual=ref-p,
                            learned_residual=predictions['full']-p,oo_min=o,oo_max=span,
                            field=field,direction=orientation,cooperative_dipole=dip,
                            full=predictions['full'],no_state=predictions['no_state'],error_gain=delta))
    stats.to_csv(OUT/'mechanistic_test_points.csv',index=False)
    state_columns={}
    for name,data in [('field',e[te]),('dipole',mu[te]),('dipole_3b',response)]:
        arr=data.cpu().numpy()
        for i in range(3):
            for j,axis in enumerate('xyz'):
                state_columns[f'{name}_{i+1}_{axis}']=arr[:,i,j]
    pd.DataFrame(dict(id=te,**state_columns)).to_csv(OUT/'polarization_response.csv',index=False)
    _,top=hydrogen_bonds(xt)
    top=top.cpu().numpy()
    candidate=np.flatnonzero((top==2)&(o>2.65)&(span<4.6))
    if not len(candidate):
        candidate=np.flatnonzero(top==2)
    k=candidate[np.argmin(np.abs(span[candidate]-np.median(span[candidate])))]
    q=xt[k:k+1]
    axis=q[:,2,0]-q[:,:2,0].mean(1)
    axis=axis/axis.norm(dim=-1,keepdim=True)
    r=torch.linspace(0,20,201,device=x.device,requires_grad=True)
    def displaced(r):
        mask=q.new_tensor([0.,0.,1.]).view(1,3,1,1)
        return q+mask*r[:,None,None,None]*axis[:,None,None,:]
    scan=model(displaced(r))
    force=torch.stack([-torch.autograd.grad(scan[:,j].sum(),r,retain_graph=True)[0] for j in (0,2,3)],1)
    oxygen_offsets = (q[0, 2, 0] - q[0, :2, 0]).detach().cpu().numpy()
    projection = oxygen_offsets @ axis[0].detach().cpu().numpy()
    perpendicular_sq = np.sum(oxygen_offsets**2, axis=1) - projection**2
    onset = np.min(np.sqrt(5.**2 - perpendicular_sq) - projection)
    cutoff = np.max(np.sqrt(9.**2 - perpendicular_sq) - projection)
    rr=r.detach().cpu().numpy()
    ss=scan.detach().cpu().numpy()
    ff=force.detach().cpu().numpy()
    midpoint=rr
    dense=q.new_tensor(midpoint)
    with torch.no_grad():
        eps=.001
        fd=(-(model(displaced(dense+eps))-model(displaced(dense-eps)))/(2*eps)).cpu().numpy()
    pd.DataFrame(np.column_stack((rr,ss,ff)),columns=['shift_A','prior','direct','ungated','full','short',
                 'force_prior','force_ungated','force_full']).to_csv(OUT/'dissociation_scan.csv',index=False)
    pd.DataFrame(dict(shift_A=midpoint,fd_force_full=fd[:,3],
                      ad_force_full=ff[:,2])).to_csv(OUT/'force_check.csv',index=False)

    diagnostics=[]
    for molecule in range(3):
        others=[i for i in range(3) if i!=molecule]
        direction=q[:,molecule,0]-q[:,others,0].mean(1)
        direction=direction/direction.norm(dim=-1,keepdim=True)
        mask=q.new_zeros((1,3,1,1))
        mask[:,molecule]=1
        def path(t):
            return q+mask*t[:,None,None,None]*direction[:,None,None,:]
        grid=torch.linspace(0,20,161,device=x.device,requires_grad=True)
        energies=model(path(grid))
        grads=[-torch.autograd.grad(energies[:,j].sum(),grid,retain_graph=True)[0]
               for j in (2,3)]
        with torch.no_grad():
            for eps in (.005,.001,.0005):
                numeric=-(model(path(grid+eps))-model(path(grid-eps)))/(2*eps)
                for j,gradient in zip((2,3),grads):
                    difference=(numeric[:,j]-gradient).abs().cpu().numpy()
                    diagnostics.append(dict(molecule='ABC'[molecule],variant='ungated' if j==2 else 'full',
                                            step_A=eps,median=float(np.median(difference)),
                                            p95=float(np.quantile(difference,.95)),maximum=float(difference.max())))
    pd.DataFrame(diagnostics).to_csv(OUT/'force_multistep_diagnostics.csv',index=False)

    def tag(a,letter,title):
        a.set_title(f'{letter}   {title}',loc='left',fontweight='bold')
    with plt.rc_context({'font.size': 25, 'axes.titlesize': 27, 'lines.linewidth': 1.15}):
        fig,ax=plt.subplots(2,3,figsize=(19,12.4),layout='constrained')
        aa=ax.flat
        h=aa[0].hexbin(ref,p,gridsize=38,bins='log',mincnt=1,cmap='Blues')
        lim=[min(ref.min(),p.min()),max(ref.max(),p.max())]
        aa[0].plot(lim,lim,':',color=GRAY,lw=.8)
        aa[0].set(xlabel='Reference 3B energy (kcal/mol)',ylabel='Polarization prior (kcal/mol)')
        aa[0].text(.04,.77,f'n = {len(te):,}'+chr(10)+f'r = {np.corrcoef(ref,p)[0,1]:.2f}'+chr(10)+f'MAE = {np.mean(abs(ref-p)):.3f}',transform=aa[0].transAxes)
        inset=aa[0].inset_axes([.65,.66,.29,.27])
        inset.hist([p,ref-p],bins=40,density=True,histtype='step',color=[BLUE,ORANGE],label=['Prior','Residual'])
        inset.legend(fontsize=20,frameon=False,loc='upper left',handlelength=.8,handletextpad=.35,borderaxespad=.3)
        inset.set(yticks=[],xlabel='kcal/mol')
        zoom=aa[0].inset_axes([.16,.12,.28,.22])
        mask=(abs(ref)<.35)&(abs(p)<.15)
        zoom.hexbin(ref[mask],p[mask],gridsize=22,bins='log',mincnt=1,cmap='Blues')
        zoom.set(xticks=[-.25,0,.25],xticklabels=['−.25','0','.25'],xlim=(-.35,.35),ylim=(-.15,.15),title='Near zero')
        zoom.tick_params(labelsize=18)
        tag(aa[0],'a','Energy decomposition')
        geom=aa[1].scatter(o,ref,c=span,s=3.2,alpha=.55,cmap='cividis',rasterized=True)
        and_prior=aa[1].scatter(o,p,s=1.8,alpha=.16,color=GRAY,rasterized=True,label='Polarization prior')
        fig.colorbar(geom,ax=aa[1],label='Maximum O–O (Å)',shrink=.65,aspect=27)
        aa[1].legend(frameon=False,loc='lower right',markerscale=1.5,handletextpad=.35)
        aa[1].set(xlabel='Minimum O–O distance (Å)',ylabel='3B energy (kcal/mol)')
        tag(aa[1],'b','Geometry dependence')
        for key,c in [(0,GRAY),(1,MINT),(2,BLUE),(3,GOLD)]:
            idx=top==key
            aa[2].scatter(dip[idx],p[idx],s=2.1,alpha=.35,color=c,label=f'{key} H bond'+('' if key==1 else 's'),rasterized=True)
        aa[2].legend(frameon=False,fontsize=20,loc="lower left",handlelength=.8,handletextpad=.35,borderaxespad=.35)
        aa[2].set(xlabel='Irreducible dipole (e Å)',ylabel='3B polarization (kcal/mol)')
        inset_c=aa[2].inset_axes([.65,.23,.30,.25])
        groups=np.array_split(np.argsort(dip),5)
        inset_c.plot(range(1,6),[np.mean(abs(ref[g])) for g in groups],color=GRAY,marker='o',ms=3,label='Mean |reference|')
        inset_c.plot(range(1,6),[np.mean(abs(ref[g]-p[g])) for g in groups],color=ORANGE,marker='s',ms=3,label='Mean |residual|')
        inset_c.set(title='Quintiles',xticks=[1,3,5],yticks=[0,.5],ylabel='kcal/mol')
        inset_c.yaxis.set_label_position('right')
        inset_c.tick_params(labelsize=18)
        inset_c.legend(fontsize=20,frameon=False,loc='upper right',bbox_to_anchor=(1.12,2.84),handlelength=.8,handletextpad=.35,borderaxespad=.2)
        tag(aa[2],'c','3B polarization')
        edges=[np.quantile(v,np.linspace(0,1,6)) for v in (field,orientation)]
        group=[np.clip(np.searchsorted(b,v,side='right')-1,0,4) for b,v in zip(edges,(field,orientation))]
        matrix=np.full((5,5),np.nan)
        counts=np.zeros((5,5),int)
        for i,j in product(range(5),repeat=2):
            hit=(group[0]==j)&(group[1]==i)
            counts[i,j]=hit.sum()
            if hit.sum()>=20: matrix[i,j]=delta[hit].mean()
        cap=np.nanmax(abs(matrix))
        heatmap=ENERGY_COLORS.reversed()
        heatmap.set_bad('#e9edf0')
        image=aa[3].imshow(matrix,origin='lower',cmap=heatmap,norm=TwoSlopeNorm(0,-cap,cap))
        for i,j in product(range(5),repeat=2):
            aa[3].text(j,i,('n.a.' if counts[i,j]==0 else str(counts[i,j])),ha='center',va='center',fontsize=22,color='white' if abs(matrix[i,j])>.65*cap else '#20252b')
        aa[3].set(xlabel='Mean field magnitude quintile',ylabel='Field direction cosine quintile',xticks=range(5),yticks=range(5),xticklabels=range(1,6),yticklabels=range(1,6))
        fig.colorbar(image,ax=aa[3],label='ΔMAE (kcal/mol)',shrink=.65,aspect=27)
        tag(aa[3],'d','Error reduction by state')
        edges=np.quantile(span,np.linspace(0,1,17))
        for key,color,label in [('reference_residual',GRAY,'Reference residual'),('learned_residual',ORANGE,'Learned correction')]:
            xxp,quant=[],[]
            for l,h in zip(edges[:-1],edges[1:]):
                mask=(span>=l)&(span<=h)
                xxp.append(np.median(span[mask]))
                quant.append(np.quantile(stats[key][mask],[.1,.5,.9]))
            z=np.array(quant)
            aa[4].plot(xxp,z[:,1],color=color,label=label)
            aa[4].fill_between(xxp,z[:,0],z[:,2],color=color,alpha=.17)
        aa[4].axhline(0,color=GRAY,lw=.6)
        aa[4].set(xlabel='Maximum O–O distance (Å)',ylabel='Residual energy (kcal/mol)')
        aa[4].legend(frameon=False,fontsize=20,loc="upper right")
        inset_e=aa[4].inset_axes([.60,.12,.31,.25])
        for line in aa[4].lines[:2]:
            inset_e.plot(*line.get_data(),color=line.get_color())
        inset_e.set(xlim=(3,5),title='3–5 Å')
        inset_e.tick_params(labelsize=18)
        pd.DataFrame({'left_A':edges[:-1],'right_A':edges[1:],
                      'count':np.histogram(span,bins=edges)[0]}).to_csv(OUT/'residual_bin_counts.csv',index=False)
        tag(aa[4],'e','Residual localization')
        lower=aa[5].inset_axes([0,.015,1,.36])
        upper=aa[5].inset_axes([0,.51,1,.41])
        aa[5].axis('off')
        for j,col,lab,lin in [(0,BLUE,'Fixed prior','--'),(2,GRAY,'Ungated','-.'),(3,TEAL,'MobiPES','-')]:
            upper.plot(rr,ss[:,j],lin,color=col,label=lab)
            lower.plot(rr,ff[:,(0,2,3).index(j)],lin,color=col)
        upper.plot(rr, ss[:,1], color='#535594', linestyle=':', label='EquiformerV2')
        for panel in (upper, lower):
            panel.axvspan(onset, cutoff, color=BLUE, alpha=.09, lw=0, zorder=0)
            for threshold in (onset, cutoff):
                panel.axvline(threshold, color=BLUE, alpha=.55, lw=.9, ls=':')
        upper.set_title('Energy during dissociation', loc='left', fontsize=17, pad=3)
        lower.set_title('Force during dissociation', loc='left', fontsize=17, pad=3)
        lower.set(xlabel='Displacement of C (Å)',ylabel='Predicted force\n(kcal/mol/Å)')
        upper.set(ylabel='Energy\n(kcal/mol)',xticklabels=[])
        upper.legend(frameon=False,fontsize=15,loc='lower right',ncol=2)
        tag(aa[5],'f','Dissociation')
        align_panel_titles(fig, ax)
        save(fig,'figure_3_physical_interpretation')

    theta=np.linspace(-180,180,73)
    shifts=np.linspace(0,4,31)
    def turn(angle,shift):
        radians=torch.as_tensor(angle,device=x.device,dtype=x.dtype)*torch.pi/180
        c,s=radians.cos()[:,None,None],radians.sin()[:,None,None]
        a=axis[:,None,:]
        v=q[:,2,1:]-q[:,2,:1]
        rot=v*c+torch.linalg.cross(a.expand_as(v),v)*s+a*(a*v).sum(-1,keepdim=True)*(1-c)
        out=q.expand(len(radians),-1,-1,-1).clone()
        out[:,2,1:]=q[:,2,:1]+rot
        out[:,2]+=torch.as_tensor(shift,device=x.device,dtype=x.dtype)[:,None,None]*a
        return out
    angle_grid,shift_grid=np.meshgrid(theta,shifts)
    configs=turn(angle_grid.ravel(),shift_grid.ravel())
    a,b=torch.triu_indices(9,9,1,device=x.device)
    idx=a//3!=b//3
    minimum=(configs.flatten(1,2)[:,a[idx]]-configs.flatten(1,2)[:,b[idx]]).norm(dim=-1).amin(1).cpu().numpy()
    with torch.no_grad():
        predictions_scan=torch.cat([model(batch) for batch in configs.split(128)]).cpu().numpy()
    predictions_scan[minimum<.8]=np.nan
    cols=['prior','direct','ungated','full','short']
    pd.DataFrame(dict(angle_deg=angle_grid.ravel(),shift_A=shift_grid.ravel(),min_interatomic_A=minimum,
                      **dict(zip(cols,predictions_scan.T)))).to_csv(OUT/'representative_scan.csv',index=False)
    plt.rcParams.update({'font.size':18,'axes.titlesize':19})
    fig=plt.figure(figsize=(15,12.4),layout='constrained')
    fig.get_layout_engine().set(rect=(.045, .012, .925, .98))
    layout=fig.add_gridspec(3, 3, height_ratios=[.94, 1.0, 1.08], width_ratios=[1, 1.55, 1.15])
    a=fig.add_subplot(layout[0,0])
    b=fig.add_subplot(layout[0,1])
    scan_panel=fig.add_subfigure(layout[1,:])
    d=fig.add_subplot(layout[0,2])
    separation_panel=fig.add_subfigure(layout[2,:])
    points=q[0].cpu().numpy()
    pd.DataFrame(dict(atom=np.tile(['O','H','H'],3),x=points.reshape(-1,3)[:,0],
                      y=points.reshape(-1,3)[:,1],z=points.reshape(-1,3)[:,2])).to_csv(OUT/'representative_structure.csv',index=False)
    (OUT/'representative_structures.xyz').write_text('9\nq-AQUA filtered index '+str(te[k])+'\n'+'\n'.join(
        f'{sym} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}' for sym,p in zip(['O','H','H']*3,points.reshape(-1,3)))+'\n')
    _,_,basis=np.linalg.svd(points[:,0]-points[:,0].mean(0))
    xy=points@basis[:2].T
    for i,m in enumerate(xy):
        for atom in m[1:]:
            a.plot([m[0,0],atom[0]],[m[0,1],atom[1]],color=GRAY,lw=1.05)
        a.scatter(*m[1:].T,s=19,facecolor='white',edgecolor=GRAY,zorder=4)
        a.scatter(*m[0],s=39,color='#b74743',zorder=5)
        a.text(*(m[0]+[.10,.12]),'ABC'[i],weight='bold')
    for i,j in combinations(range(3),2):
        a.plot(*xy[[i,j],0].T,':',color='#999999')
        a.text(*(xy[[i,j],0].mean(0)+([-0.28,0] if (i,j)==(1,2) else [0,0])),f'{oo[k,list(combinations(range(3),2)).index((i,j))]:.2f} Å',fontsize=12)
    for vec,color,lab in [(e[te[k]],BLUE,'Field'),(mu[te[k]],ORANGE,'Dipole')]:
        v=vec.cpu().numpy()@basis[:2].T
        scale=.8/max(np.linalg.norm(vec.cpu().numpy(),axis=1).max(),1e-8)
        origin=xy[:,0]+[0,.055 if lab=='Field' else -.055]
        a.quiver(*origin.T,*((v*scale*.99).T),angles='xy',scale_units='xy',scale=1,color=color,label=lab,zorder=6)
    a.set_aspect('equal')
    a.margins(.34)
    a.axis('off')
    a.legend(frameon=False,loc='lower right',bbox_to_anchor=(1,-.24),title='Independently scaled')
    tag(a,'a','Initial geometry')
    a.set_anchor('N')
    b.axis('off')
    tag(b,'b','Prior and correction maps')
    radius=np.nanmax(abs(predictions_scan[:,[0,4]]))
    for left,j,title in ((0,0,'Polarization prior'),(.55,4,'Learned correction')):
        panel=b.inset_axes([left+.025,.37,.35,.49])
        values=predictions_scan[:,j].reshape(angle_grid.shape)

        mesh=panel.pcolormesh(theta,shifts,values,shading='auto',cmap=ENERGY_COLORS,norm=TwoSlopeNorm(0,-radius,radius))
        panel.set(title=title,xlabel='Rotation (°)',xticks=[-180,0,180])
        panel.set_ylabel('Displacement (Å)' if j==0 else '')
        if j==4:
            panel.tick_params(labelleft=False)
    color_axis=b.inset_axes([.20,.105,.59,.018])
    fig.colorbar(mesh,cax=color_axis,orientation='horizontal',label='Shared energy scale (kcal/mol)')
    path=predictions_scan.reshape(len(shifts),len(theta),5)[0]
    executable=OUT/'reference_work/qAQUA_v1/src/scan3.exe'
    reference_path=None
    cached_reference=OUT/'official_reference_curve.csv'
    if cached_reference.exists() and int(te[k])==21319:
        reference=pd.read_csv(cached_reference)
        np.testing.assert_allclose(reference.angle_deg,theta)
        reference_path=reference.official_fitted_3b.to_numpy()
    elif executable.exists():
        coords=configs[:len(theta)].cpu().numpy()
        positions=np.concatenate((coords[:,:,1:].reshape(-1,6,3),coords[:,:,0]),axis=1)
        ref_proc=subprocess.run([str(executable.resolve())],cwd=executable.parent,
                                input=''.join(' '.join(map(str,v.flatten()))+chr(10) for v in positions),
                                capture_output=True,text=True,check=True)
        reference_path=np.loadtxt(ref_proc.stdout.splitlines())[:,0]
        reference_path[minimum[:len(theta)]<.8]=np.nan
        pd.DataFrame(dict(angle_deg=theta,official_fitted_3b=reference_path)).to_csv(
            OUT/'official_reference_curve.csv',index=False)
    original=int(np.argmin(abs(theta)))
    valid=np.flatnonzero(np.isfinite(path[:,0]))
    indices=sorted([int(valid[np.argmin(path[valid,0])]),original,int(valid[np.argmax(path[valid,0])])])
    for j,idx in enumerate(indices):
        prior_value,correction,total=path[idx,[0,4,3]]
        d.bar(j,prior_value,width=.21,color=BLUE,label='Prior' if j==0 else None)
        d.bar(j,correction,bottom=prior_value,width=.21,color=ORANGE,label='Correction' if j==0 else None)
        d.plot([j-.145,j+.145],[total,total],color=TEAL,lw=2,label='MobiPES total' if j==0 else None)
        if reference_path is not None:
            d.scatter(j,reference_path[idx],facecolors='white',edgecolors=GRAY,s=20,zorder=6,label='Fitted 3B' if j==0 else None)
        if idx==original:
            d.scatter(j+.10,ref[k],color='#212529',s=14,zorder=5,label='CCSD(T)')
    d.axhline(0,lw=.7,color=GRAY)
    d.set(xticks=range(3),xticklabels=[f'{theta[i]:.0f}°' for i in indices],
          xlabel='Selected orientations',ylabel='Energy (kcal/mol)')
    d.legend(frameon=False,fontsize=13,handlelength=1.2,handletextpad=.45)
    tag(d,'d','3B energy decomposition')
    from mobipes.analysis.q_aqua_rotation_timeline import draw_scan
    rotation_ax = draw_scan(scan_panel, letter='c', title='Rotation scan')
    separation_ax = draw_scan(separation_panel, distance=True, letter='e', title='Short-range separation scan')
    limits = [panel.get_ylim() for panel in (rotation_ax, separation_ax)]
    low = min(bottom for bottom, _ in limits)
    high = max(top for _, top in limits)
    for panel in (rotation_ax, separation_ax):
        panel.set_ylim(low, high + .55 * (high - low))
    save(fig,'figure_4_trimer_energy_landscape')
    check_force=fd[:,3]
    print('case',int(te[k]),'test',len(te),'MAE state/no-state',np.abs(ref-predictions['full']).mean(),np.abs(ref-predictions['no_state']).mean(),
          'force discrepancy median/max',np.median(abs(check_force-ff[:,2])),max(abs(check_force-ff[:,2])))


def align_panel_titles(fig, rows):
    """Align title baselines to the topmost title in each panel row."""
    fig.canvas.draw()
    fig.set_layout_engine('none')
    for row in rows:
        titles = [panel._left_title for panel in row]
        anchors = [fig.transFigure.inverted().transform(
            title.get_transform().transform(title.get_position())) for title in titles]
        baseline = max(anchor[1] for anchor in anchors)
        for panel, title in zip(row, titles):
            fig.text(panel.get_position(original=True).x0, baseline, title.get_text(),
                     fontproperties=title.get_fontproperties(), va='baseline')
            title.set_visible(False)


def save(fig,name):
    for suffix in ('pdf','svg','png'):
        fig.savefig(OUT/f'{name}.{suffix}',dpi=350,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    main()
