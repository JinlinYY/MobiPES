"""Shared EquiformerV2 scalar geometry readout."""

import torch
from torch_geometric.data import Batch

WIDTH = 32
def encode(model, x):
    batch_size, order = x.shape[:2]
    n = order*3
    pos = x.reshape(-1,3)
    data = Batch(pos=pos, atomic_numbers=torch.tensor([8,1,1],device=x.device).repeat(batch_size*order),
                 natoms=torch.full((batch_size,),n,device=x.device),
                 batch=torch.arange(batch_size,device=x.device).repeat_interleave(n))
    node = model(data)['node_embedding'].embedding[:,0]
    return node.reshape(batch_size,order,3,-1).sum(dim=(1,2))


def make_backbone(device):
    from fairchem.core.models.equiformer_v2.equiformer_v2 import EquiformerV2Backbone

    return EquiformerV2Backbone(use_pbc=False,regress_forces=False,max_neighbors=24,max_radius=12.,
             max_num_elements=10,num_layers=2,sphere_channels=WIDTH,attn_hidden_channels=32,
             num_heads=4,attn_alpha_channels=8,attn_value_channels=8,ffn_hidden_channels=64,
             lmax_list=[2],mmax_list=[1],num_distance_basis=32,edge_channels=32,
             use_gate_act=True,use_sep_s2_act=False,
             alpha_drop=0.,drop_path_rate=0.,avg_degree=5.).to(device)
