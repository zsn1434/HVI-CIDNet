"""Fit and independently rank a restricted normal-to-low luminance model for BA."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from experiments.aa import thumbnail
from experiments.af_backbone import conv
from experiments.ay import luma
from experiments.runner import Pairs, save_checkpoint


def pooled_luma(rgb):
    return F.avg_pool2d(luma(rgb), 4, 4, ceil_mode=True, count_include_pad=False)


class ExposureCurve(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(conv(3, 32, 3), nn.SiLU(), nn.AvgPool2d(2),
                                     conv(32, 32, 3), nn.SiLU(), nn.AdaptiveAvgPool2d(1),
                                     conv(32, 8))

    def knots(self, small):
        increments = F.softplus(self.encoder(small).flatten(1))
        knots = increments.cumsum(1) / (1 + increments.sum(1, keepdim=True))
        return F.pad(knots, (1, 0))

    def forward(self, light, knots):
        position = light.flatten(1).clamp(0, 1) * 8
        left = position.long().clamp(max=7)
        result = torch.lerp(knots.gather(1, left), knots.gather(1, left + 1), position - left)
        return result.reshape_as(light)


def read_curve(path, model):
    checkpoint = torch.load(path, map_location='cpu')
    if checkpoint.get('kind') != 'ba-curve-v1':
        raise ValueError(f'Expected BA exposure curve weights in {path}')
    model.load_state_dict(checkpoint['model'])
    return checkpoint['global_scale']


def fit(args):
    if args.out.exists():
        raise ValueError(f'{args.out} already exists; choose a new curve file')
    torch.manual_seed(args.seed)
    model = ExposureCurve().to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = DataLoader(Pairs(args.train_dir), shuffle=True, batch_size=1)
    xy, xx = 0., 0.
    for epoch in range(args.epochs):
        total = 0.
        for low, target in loader:
            low, target = low.to(args.device), target.to(args.device)
            light, observed = pooled_luma(target), pooled_luma(low)
            pred = model(light, model.knots(thumbnail(low)))
            loss = F.l1_loss(pred, observed)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()
            if epoch == 0:
                xy += (light * observed).sum().item()
                xx += light.square().sum().item()
        print(json.dumps({'epoch': epoch + 1, 'curve_mae': total / len(loader)}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint({'kind': 'ba-curve-v1', 'model': model.state_dict(), 'global_scale': xy / max(xx, 1e-12)},
                    args.out)


def concordance(reference, proxy):
    good = valid = 0
    for i, error in enumerate(reference):
        for j in range(i):
            diff = error - reference[j]
            if abs(diff) > 1e-8:
                product = diff * (proxy[i] - proxy[j])
                good += 1 if product > 0 else 0.5 if product == 0 else 0
                valid += 1
    return good, valid


@torch.inference_mode()
def rank(args):
    model = ExposureCurve().to(args.device).eval()
    gain = read_curve(args.checkpoint, model)
    learned, simple, valid = 0., 0., 0
    pairs = Pairs(args.val_dir)
    for low, target in pairs:
        low, target = low[None].to(args.device), target[None].to(args.device)
        ramp = torch.linspace(-1, 1, target.size(-1), device=target.device)
        knots, observed = model.knots(thumbnail(low)), pooled_luma(low)
        rgb_mse, curve_mse, linear_mse = [], [], []
        for scale in (1., 0.70, 0.85, 1.15, 1.30, 1 + 0.35 * ramp, 1 - 0.35 * ramp):
            candidate = (target * scale).clamp(0, 1)
            light = pooled_luma(candidate)
            rgb_mse.append(F.mse_loss(candidate, target).item())
            curve_mse.append(F.mse_loss(model(light, knots), observed).item())
            linear_mse.append(F.mse_loss(gain * light, observed).item())
        correct, count = concordance(rgb_mse, curve_mse)
        learned += correct
        simple += concordance(rgb_mse, linear_mse)[0]
        valid += count
    print(json.dumps({
        'images': len(pairs), 'valid_pairs': valid,
        'curve_agreement': learned / valid if valid else None,
        'global_gain_agreement': simple / valid if valid else None,
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('fit')
    train.add_argument('--train-dir', type=Path, required=True)
    train.add_argument('--out', type=Path, required=True)
    train.add_argument('--epochs', type=int, default=20)
    train.add_argument('--lr', type=float, default=0.001)
    train.add_argument('--seed', type=int, default=42)
    check = commands.add_parser('rank')
    check.add_argument('--val-dir', type=Path, required=True)
    check.add_argument('--checkpoint', type=Path, required=True)
    for sub in (train, check):
        sub.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.command == 'fit':
        if args.epochs < 1 or not 0 < args.lr < float('inf'):
            parser.error('epochs and lr must be positive and finite')
        fit(args)
    else:
        rank(args)


if __name__ == '__main__':
    main()
