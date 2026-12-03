"""Fit the MobiPES energy and site-response readouts."""
import time

import torch
from torch import nn

from mobipes.model import make_energy_readout, predict_energy, response_increment


def fit(inputs, local, prior, gate, target, train, val, test, seed, variant, bounded=False, learning_rate=.001, return_head=False):
    torch.manual_seed(seed)
    device = inputs.device
    head = make_energy_readout(inputs.shape[-1], device)
    response = None
    if variant=='shared':
        response = nn.Sequential(nn.Linear(local[0].shape[-1],64),nn.SiLU(),
                                 nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1)).to(device)
        nn.init.zeros_(response[-1].weight)
        nn.init.zeros_(response[-1].bias)
        norm = local[0][train].flatten(0,1)
        mean,sd = norm.mean(0),norm.std(0).clamp_min(1e-5)
    params = list(head.parameters()) + (list(response.parameters()) if response else [])
    opt = torch.optim.AdamW(params,lr=learning_rate)

    def predict(idx):
        prediction = predict_energy(head, inputs[idx], prior[idx], gate[idx])
        if response is not None:
            values,strength,sign = local
            prediction = prediction+response_increment(response,(values[idx],strength[idx],sign),mean,sd,bounded)
        return prediction

    start = time.perf_counter()
    best = float('inf')
    train_idx = torch.as_tensor(train,device=device)
    for epoch in range(1,101):
        for idx in train_idx[torch.randperm(len(train),device=device)].split(256):
            loss = (predict(idx)-target[idx]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            score = float((predict(val)-target[val]).square().mean())
        if score<best:
            best,best_epoch = score,epoch
            saved = [{k:v.detach().clone() for k,v in m.state_dict().items()}
                     for m in ([head,response] if response else [head])]
        if epoch-best_epoch>=20:
            break
    for m,state in zip(([head,response] if response else [head]),saved):
        m.load_state_dict(state)
    with torch.no_grad():
        prediction = predict(test)
    return prediction,(head if return_head else ((response,mean,sd) if response else None)),dict(
        epoch=epoch,best_epoch=best_epoch,validation_mse=best,seconds=time.perf_counter()-start,
        trainable_parameters=sum(p.numel() for p in params))
