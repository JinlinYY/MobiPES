"""Train water dimer models and evaluate few-shot many-body adaptation."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mobipes.data.datasets import load, mbgdml_water
from mobipes.data.splits import parent_partition, partition
from mobipes.encoder import WIDTH, encode, make_backbone
from mobipes.experiments.reporting import write_rows
from mobipes.polarization import (
    COULOMB_KCAL_ANGSTROM,
    Polarization,
    energy_force_design,
    envelope,
    fit_coefficients,
    fit_energy_force,
    mobius,
)


def run(args, seed):
    torch.manual_seed(seed)
    device = torch.device(args.device)
    backbone = make_backbone(device)
    head = nn.Linear(WIDTH, 1, bias=False).to(device)
    polar = Polarization(energy_scale=COULOMB_KCAL_ANGSTROM).to(device)

    def pair(x):
        return polar(x) + head(encode(backbone, x)).flatten() * envelope(x)

    def tensors(order):
        if args.dataset == 'mbgdml':
            x, y, _, groups = mbgdml_water(order)
            train, val, test = parent_partition(groups, seed, args.limit)
        else:
            x, y = load(args.dataset, order)
            train, val, test = partition(x, seed, args.limit)
        return (torch.as_tensor(x, dtype=torch.float32, device=device),
                torch.as_tensor(y, dtype=torch.float32, device=device), train, val[:args.test_limit], test[:args.test_limit])

    x, y, train, val, test = tensors(2)
    modules = (backbone, head, polar)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def snapshot():
        return [{key: value.detach().clone() for key, value in module.state_dict().items()}
                for module in modules]

    def restore(state):
        for module, weights in zip(modules, state):
            module.load_state_dict(weights)
            module.eval().requires_grad_(False)

    @torch.no_grad()
    def dimer_predictions(indices):
        return torch.cat([pair(x[ix]) for ix in np.array_split(indices, (len(indices)+127)//128)])

    def train_dimer(stage, parameters, lr):
        optimizer = torch.optim.AdamW(parameters, lr=lr)
        best_state = snapshot()
        best = float((dimer_predictions(val)-y[val]).abs().mean()) if stage == 'last_block' else float('inf')
        best_epoch = 0
        rng = np.random.default_rng(seed)
        history = []
        for epoch in range(1, args.epochs + 1):
            for batch in np.array_split(rng.permutation(train), (len(train) + 127)//128):
                loss = nn.functional.smooth_l1_loss(pair(x[batch]), y[batch])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            error = float((dimer_predictions(val)-y[val]).abs().mean())
            if not np.isfinite(error):
                raise RuntimeError(f'Nonfinite validation MAE in {stage}, seed {seed}, epoch {epoch}')
            history.append(dict(epoch=epoch, validation_mae=error))
            if error < best:
                best, best_epoch, best_state = error, epoch, snapshot()
            if epoch == 1 or epoch % 5 == 0 or epoch-best_epoch >= args.patience:
                print(f'{seed} {stage} epoch {epoch}: MAE {error:.6f}, best {best_epoch}', flush=True)
            if epoch-best_epoch >= args.patience:
                break
        stem = args.output.with_name(f'{args.output.stem}_{seed}_{stage}')
        write_rows(stem.with_suffix('.history.csv'), history)
        torch.save(dict(seed=seed, dataset=args.dataset, validation_mae=best,
                        best_epoch=best_epoch, epochs_run=epoch,
                        backbone=best_state[0], pair_head=best_state[1], polarization=best_state[2], polarization_energy_scale=polar.energy_scale),
                   stem.with_suffix('.pt'))
        restore(best_state)
        return dict(best_epoch=best_epoch, epochs_run=epoch, validation_mae=best,
                    dimer_test_mae=float((dimer_predictions(test)-y[test]).abs().mean()))

    backbone.eval()
    direct = train_dimer('pretrain', [*backbone.parameters(), *head.parameters(), *polar.parameters()], .002)
    if args.dimer_only:
        return [dict(seed=seed, dataset=args.dataset, **direct)]
    rows = evaluate(args, seed, tensors, backbone, polar, pair, device, 'direct', direct)
    if args.backbone_ablation:
        backbone.blocks[-1].requires_grad_(True)
        tuned = train_dimer('last_block', backbone.blocks[-1].parameters(), .0002)
        rows.extend(evaluate(args, seed, tensors, backbone, polar, pair, device, 'last_block', tuned))
    return rows


def evaluate(args, seed, tensors, backbone, polar, pair, device, backbone_mode, training):
    rows = []
    trimer_weights = {}
    orders = {"q-aqua": [3, 4], "phyneo": [3, 4, 5, 8], "mbgdml": [3]}[args.dataset]
    for order in orders:
        x, y, train, _, test = tensors(order)
        indices = np.r_[train, test]
        def quantities(batch):
            k = batch.shape[1]
            if args.dataset != 'phyneo':
                baseline = batch.new_zeros(len(batch))
                physical = mobius(lambda subset: polar(batch[:, subset]), k)
            else:
                baseline = sum(pair(batch[:, ij]) for ij in combinations(range(k), 2))
                physical = polar(batch) - sum(polar(batch[:, ij]) for ij in combinations(range(k), 2))
            return baseline, physical

        def basis(batch, use_mobius):
            feature = (mobius(lambda subset: encode(backbone, batch[:, subset]), 3)
                       if use_mobius else encode(backbone, batch))
            return feature * envelope(batch)[:, None]

        force_target = None
        if args.dataset == 'mbgdml':
            force_target = torch.as_tensor(mbgdml_water(order)[2][indices], dtype=torch.float64, device=device)
            force_prior = torch.cat([
                energy_force_design(lambda batch: quantities(batch)[1][:, None], part.requires_grad_())[1][..., 0]
                for part in x[indices].split(32)
            ]).double()

        with torch.no_grad():
            batches = list(x[indices].split(64))
            values = [quantities(batch) for batch in batches]
            baseline, physical = (torch.cat(column).double() for column in zip(*values))
            target = y[indices].double()
            for variant, prior, use_mobius in (
                ('low_order', baseline, None), ('polarization', baseline + physical, None),
                ('direct_basis', baseline, False), ('mobius_basis', baseline, True),
                ('polarization_mobius', baseline + physical, True),
            ):
                if order == 4 and args.dataset == "q-aqua" and use_mobius is not None:
                    continue
                design = None
                if use_mobius is not None and (order == 3 or args.dataset == 'phyneo'):
                    design = torch.cat([sum(basis(batch[:, s], use_mobius)
                                            for s in combinations(range(order), 3))
                                        for batch in batches]).double()
                budgets = sorted(set(min(n, len(train)) for n in args.budgets)) if design is not None else [0]
                for budget in budgets:
                    predicted_force = (force_prior if variant.startswith("polarization")
                                       else torch.zeros_like(force_prior)) if force_target is not None else None
                    prediction = prior
                    if budget:
                        if order == 3:
                            weight = fit_coefficients(design[:budget], (target-prior)[:budget], args.ridge)
                            if force_target is not None:
                                with torch.enable_grad():
                                    gradients = torch.cat([
                                        energy_force_design(lambda batch: basis(batch, use_mobius),
                                                            part.detach().requires_grad_())[1]
                                        for part in x[indices].split(32)
                                    ]).double()
                                weight = fit_energy_force(design[:budget], (target-prior)[:budget],
                                                          gradients[:budget],
                                                          (force_target-predicted_force)[:budget],
                                                          args.ridge, args.force_weight)
                                predicted_force = predicted_force + gradients @ weight
                            trimer_weights[variant, budget] = weight
                        else:
                            weight = trimer_weights.get((variant, budget))
                            if weight is None:
                                continue
                        prediction = prior + design @ weight
                    truth = target[len(train):]
                    residual = prediction[len(train):] - truth
                    rows.append(dict(seed=seed, dataset=args.dataset, order=order, backbone=backbone_mode, **training,
                                     variant=variant, trimer_labels=budget, n_test=len(test),
                                     force_rmse=(float((predicted_force[len(train):] - force_target[len(train):]).square().mean().sqrt())
                                                 if force_target is not None else None),
                                     mae=float(residual.abs().mean()), rmse=float(residual.square().mean().sqrt()),
                                     r2=float(1-residual.square().sum()/(truth-truth.mean()).square().sum())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['q-aqua', 'phyneo', 'mbgdml'], default='q-aqua')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--backbone-ablation', action='store_true')
    parser.add_argument('--dimer-only', action='store_true',
                        help='Train the dimer encoder and save its checkpoint without fitting higher orders')
    parser.add_argument('--seeds', nargs='+', type=int, default=[101, 102, 103, 104, 105])
    parser.add_argument('--budgets', nargs='+', type=int, default=[10, 20, 50, 100])
    parser.add_argument('--limit', type=int, default=1000000)
    parser.add_argument('--test-limit', type=int, default=None)
    parser.add_argument('--force-weight', type=float, default=1.)
    parser.add_argument('--ridge', type=float, default=.1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.dimer_only and args.backbone_ablation:
        parser.error('--dimer-only and --backbone-ablation are mutually exclusive')
    rows = []
    for seed in args.seeds:
        rows.extend(run(args, seed))
        write_rows(args.output, rows)

if __name__ == '__main__':
    main()
