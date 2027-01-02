"""Shared, paired LOL training and evaluation for the independent CIDNet experiments."""
import argparse
import json
import math
import os
import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor

from loss.losses import EdgeLoss, PerceptualLoss, SSIM
from measure import calculate_psnr, calculate_ssim
from net.CIDNet import CIDNet


LOSS_DEFAULTS = dict(l1_weight=1.0, ssim_weight=0.5, edge_weight=50.0,
                     hvi_weight=1.0, perceptual_weight=0.01)


def image_index(folder):
    images = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}:
            # Synthetic pairs also use lowrXXXXXXXXt / normalrXXXXXXXXt.
            key = re.sub(r'^(low|normal|high)[_-]?(?=\d|r[0-9a-f]{8}t$)', '', path.stem.lower())
            if key in images:
                raise ValueError(f'Duplicate pair identifier {key} in {folder}')
            images[key] = path
    return images


class Pairs(Dataset):
    def __init__(self, root, crop=0, *, full_image_training=False):
        low_dir, gt_dir = ('Low', 'Normal') if (root / 'Low').is_dir() else ('low', 'high')
        low, gt = image_index(root / low_dir), image_index(root / gt_dir)
        if not low or low.keys() != gt.keys():
            raise ValueError(f'Empty or unmatched pairs in {root}, mismatches: {sorted(low.keys() ^ gt.keys())[:5]}')
        self.pairs = [(low[k], gt[k]) for k in sorted(low)]
        self.crop = crop
        self.full_image_training = full_image_training

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        return self.load_images(self.pairs[index])

    def load_images(self, paths):
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert('RGB'))
        w, h = images[0].size
        if images[1].size != (w, h):
            raise ValueError(f'Size mismatch for {paths}')
        if self.crop:
            if min(h, w) < self.crop:
                raise ValueError(f'{paths[0]} smaller than --crop {self.crop}')
            x = random.randint(0, w - self.crop)
            y = random.randint(0, h - self.crop)
            images = [im.crop((x, y, x + self.crop, y + self.crop)) for im in images]
        if self.crop or self.full_image_training:
            for flip in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
                if random.random() < 0.5:
                    images = [im.transpose(flip) for im in images]
        tensors = tuple(to_tensor(image) for image in images)
        if self.full_image_training:
            return tuple(padded_input(tensor) for tensor in tensors)
        return tensors


def noisy_views(low, std):
    return [(low + std * torch.randn_like(low)).clamp(0, 1) for _ in range(2)]


class Objective(nn.Module):
    """RGB and HVI reconstruction, with the original VGG feature objective."""
    def __init__(self, perceptual_weight, *, l1_weight=1.0, ssim_weight=0.5,
                 edge_weight=50.0, hvi_weight=1.0):
        super().__init__()
        self.l1_weight = l1_weight
        self.hvi_weight = hvi_weight
        self.edge = EdgeLoss(loss_weight=edge_weight) if edge_weight else None
        self.ssim = SSIM(weight=ssim_weight) if ssim_weight else None
        self.weight = perceptual_weight
        self.vgg = None
        if self.weight:
            layers = dict.fromkeys(('conv1_2', 'conv2_2', 'conv3_4', 'conv4_4'), 1)
            self.vgg = PerceptualLoss(layers, criterion='mse')

    def forward(self, model, output, target):
        rec = (output.new_zeros(()) if self.l1_weight or self.edge or self.ssim
               else output.sum() * 0.0)
        perceptual = output.new_zeros(())
        domains = [(output, target, 1.0)]
        if self.hvi_weight:
            domains.append((model.HVIT(output), model.HVIT(target), self.hvi_weight))
        for pred, gt, weight in domains:
            if self.l1_weight:
                rec = rec + weight * self.l1_weight * F.l1_loss(pred, gt)
            if self.edge is not None:
                rec = rec + weight * self.edge(pred, gt)
            if self.ssim is not None:
                rec = rec + weight * self.ssim(pred, gt)
            if self.vgg is not None:
                perceptual = perceptual + weight * self.weight * self.vgg(pred, gt)[0]
        return rec, perceptual


def standard_backward(model, low, target, objective, args):
    rec, perceptual = objective(model, model(low), target)
    loss = rec + perceptual
    loss.backward()
    return loss.detach()


def padded_input(low):
    h, w = low.shape[-2:]
    return F.pad(low, (0, -w % 8, 0, -h % 8), mode='reflect')


@torch.inference_mode()
def evaluate(model, pairs, device, lpips_net, alpha, protocol='plain', gt_mean=False, predict=None):
    model.eval()
    transform = model.trans
    saved = transform.gated, transform.gated2, transform.alpha
    try:
        transform.gated = protocol == 'lolv1'
        transform.gated2 = protocol == 'lolv2-real'
        transform.alpha = 0.8 if transform.gated2 else 1.0
        return paired_metrics(model, pairs, device, lpips_net, alpha, gt_mean, predict)
    finally:
        transform.gated, transform.gated2, transform.alpha = saved


def paired_metrics(model, pairs, device, lpips_net, alpha, gt_mean, predict):
    totals = {'psnr': 0., 'ssim': 0.}
    if lpips_net is not None:
        totals['lpips'] = 0.
    for index, (low, target) in enumerate(DataLoader(pairs, batch_size=1)):
        h, w = low.shape[-2:]
        if min(h, w) < 11:
            raise ValueError('SSIM needs images of at least 11 x 11 pixels')
        low = padded_input(low.to(device))
        output = model(low) if predict is None else predict(low, index)
        pred = (alpha * output[..., :h, :w]).clamp(0, 1)
        # Match torchvision ToPILImage in the original 8-bit evaluation.
        pred = pred.mul(255).byte()
        gt = target.mul(255).round().byte()
        pred_rgb = pred[0].permute(1, 2, 0).cpu().numpy()
        gt_rgb = gt[0].permute(1, 2, 0).numpy()
        if gt_mean:
            pred_mean = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2GRAY).mean()
            gt_gray = cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2GRAY).mean()
            if pred_mean > 0:
                pred_rgb = np.clip(pred_rgb * (gt_gray / pred_mean), 0, 255)
                pred = torch.as_tensor(pred_rgb, device=device).permute(2, 0, 1).unsqueeze(0)
        totals['psnr'] += float(calculate_psnr(pred_rgb, gt_rgb))
        totals['ssim'] += float(calculate_ssim(pred_rgb, gt_rgb))
        if lpips_net is not None:
            totals['lpips'] += lpips_net(pred.float() / 127.5 - 1, gt.to(device).float() / 127.5 - 1).item()
    return {key: value / len(pairs) for key, value in totals.items()}


def read_checkpoint(path, variant):
    checkpoint = torch.load(path, map_location='cpu')
    if checkpoint['variant'] != variant:
        raise ValueError(f"Expected {variant}, found {checkpoint['variant']} in {path}")
    return checkpoint


def load_model(path, model, variant):
    checkpoint = read_checkpoint(path, variant)
    model.load_state_dict(checkpoint['model'])
    return checkpoint


def save_checkpoint(state, path):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)


def main(variant, model_class, backward, add_options=None, *, configure=None,
         resume_keys=(), train_dataset=None, evaluation_predictor=None, init_variant=None, prepare_train=None,
         before_epoch=None, after_epoch=None, setup_run=None, model_keys=()):
    parser = argparse.ArgumentParser(description=f'HVI experiment {variant}')
    parser.add_argument('command', choices=['train', 'eval'])
    parser.add_argument('--train-dir', type=Path)
    parser.add_argument('--val-dir', type=Path, help='Paired validation or evaluation directory')
    parser.add_argument('--out', type=Path, help='Training run directory')
    parser.add_argument('--checkpoint', type=Path, help='Experiment checkpoint for evaluation')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--init', type=Path, help='Original CIDNet state_dict for warm start')
    if init_variant:
        source_name, source_class = init_variant
        group.add_argument('--init-' + source_name.replace('_', '-'), dest='source_checkpoint',
                           type=Path, help=f'Warm start matching weights from a {source_name} runner checkpoint')
    group.add_argument('--resume', action='store_true', help='Resume latest.pt from --out')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--crop', type=int, default=256, help='Training crop in pixels, or 0 for whole images')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--l1-weight', type=float, default=LOSS_DEFAULTS['l1_weight'])
    parser.add_argument('--ssim-weight', type=float, default=LOSS_DEFAULTS['ssim_weight'])
    parser.add_argument('--edge-weight', type=float, default=LOSS_DEFAULTS['edge_weight'])
    parser.add_argument('--hvi-weight', type=float, default=LOSS_DEFAULTS['hvi_weight'])
    parser.add_argument('--perceptual-weight', type=float, default=LOSS_DEFAULTS['perceptual_weight'])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval-every', type=int, default=10)
    parser.add_argument('--alpha', type=float, default=1., help='Fixed output gain for evaluation')
    parser.add_argument('--eval-protocol', choices=('plain', 'lolv1', 'lolv2-real'), default='plain',
                        help='Validation/test HVI output settings: plain, gated, or gated2 with alpha=0.8')
    parser.add_argument('--gt-mean', action='store_true', help='Match each predicted gray mean to its reference')
    parser.add_argument('--lpips', action='store_true', help='Include pretrained AlexNet LPIPS in evaluation')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    if add_options:
        add_options(parser)
    args = parser.parse_args()
    if args.command == 'eval' and (not args.val_dir or not args.checkpoint):
        parser.error('eval needs --val-dir and --checkpoint')
    if args.command == 'train' and not args.train_dir:
        parser.error('train needs --train-dir')
    if min(args.epochs, args.batch_size, args.eval_every) < 1 or args.crop < 0 or args.crop % 8:
        parser.error('epochs, batch size and interval must be positive. Use crop 0 or a positive multiple of eight')
    if args.eval_protocol != 'plain' and args.alpha != 1:
        parser.error('--alpha is an external gain for plain mode; named protocols set their own gain')
    loss_config = {key: getattr(args, key) for key in LOSS_DEFAULTS}
    if any(not math.isfinite(value) or value < 0 for value in loss_config.values()):
        parser.error('loss weights must be finite and nonnegative')
    if args.lr <= 0 or args.alpha <= 0 or args.workers < 0:
        parser.error('invalid learning rate, evaluation gain or worker count')
    if variant == 'd' and args.command == 'train' and args.perceptual_weight == 0:
        parser.error('D requires a nonzero perceptual loss')
    if variant == 'i' and not 0 < args.hard_fraction <= 1:
        parser.error('--hard-fraction must be in (0, 1]')
    weights = ('consistency_weight', 'noise_std', 'band_weight', 'chroma_weight', 'hard_weight')
    if any(not math.isfinite(getattr(args, key, 0)) or getattr(args, key, 0) < 0 for key in weights):
        parser.error('noise and auxiliary loss weights must be nonnegative')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    # Structural ablations may omit entire heads. Recover their constructor
    # arguments before strict loading, even when two groups have identical keys.
    checkpoint = read_checkpoint(args.checkpoint, variant) if args.command == 'eval' else None
    model_kwargs = {}
    for key in model_keys:
        value = getattr(args, key)
        if checkpoint is not None:
            saved = checkpoint['config'][key]
            if value is not None and value != saved:
                parser.error(f'checkpoint uses {key}={saved}, requested {value}')
            value = saved
        if value is None:
            parser.error(f"train needs --{key.replace('_', '-')}")
        model_kwargs[key] = value
    model = model_class(**model_kwargs).to(device)
    print(f'{variant}: {sum(p.numel() for p in model.parameters()):,} parameters', flush=True)
    validation = Pairs(args.val_dir) if args.val_dir else None
    lpips_net = None
    if args.lpips:
        import lpips
        lpips_net = lpips.LPIPS(net='alex').to(device).eval()
    if args.command == 'eval':
        model.load_state_dict(checkpoint['model'])
        if configure:
            configure(model, checkpoint["config"])
        if setup_run:
            setup_run(model, args, checkpoint["config"], validation)
        predict = evaluation_predictor(model, validation, device, args) if evaluation_predictor else None
        print(json.dumps(evaluate(model, validation, device, lpips_net, args.alpha,
                                  args.eval_protocol, args.gt_mean, predict)))
        return

    if configure:
        configure(model, vars(args))
    if setup_run:
        setup_run(model, args, vars(args), validation)
    train = (train_dataset(args) if train_dataset else
             Pairs(args.train_dir, args.crop, full_image_training=args.crop == 0))
    out = args.out or Path('results/experiments') / args.train_dir.parent.name / variant
    out.mkdir(parents=True, exist_ok=True)
    latest = out / 'latest.pt'
    if not args.resume and any(out.iterdir()):
        parser.error(f'{out} already contains files; use --resume or another --out')
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    if args.init:
        # Validate all baseline keys/shapes before accepting missing variant-specific tensors.
        state = torch.load(args.init, map_location='cpu')
        CIDNet().load_state_dict(state, strict=True)
        model.load_state_dict(state, strict=False)
    if init_variant and args.source_checkpoint:
        source = source_class()
        load_model(args.source_checkpoint, source, source_name)
        result = model.load_state_dict(source.state_dict(), strict=False)
        print(f'Initialized from {source_name}; {len(result.missing_keys)} new and '
              f'{len(result.unexpected_keys)} replaced tensors', flush=True)
        del source
    if prepare_train and not args.resume:
        prepare_train(model, args)
    # setup_run can disable inactive loss modules for a calibration-only run.
    objective = Objective(**{k: config[k] for k in LOSS_DEFAULTS}).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)
    history = []
    best, start = -math.inf, 0
    if args.resume:
        state = load_model(latest, model, variant)
        old_config = {'eval_protocol': 'plain', 'gt_mean': False, **LOSS_DEFAULTS, **state['config']}
        for key in ('eval_protocol', 'gt_mean', *model_keys, *resume_keys, 'epochs', 'train_dir', 'crop', 'batch_size', *LOSS_DEFAULTS, 'alpha', 'val_dir',
                    'seed', 'lr', 'noise_std', 'bands', 'band_mode', 'band_weight',
                    'consistency_weight', 'disable_projection', 'chroma_weight', 'hard_weight', 'hard_fraction'):
            if config.get(key) != old_config.get(key):
                parser.error(f'--resume requires the same {key}')
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start, best = state['epoch'], state['best_psnr']
        history = state['history']
        # The checkpoint is authoritative if interrupted between save and log append.
        log_tmp = out / 'metrics.tmp'
        log_tmp.write_text(''.join(json.dumps(row) + '\n' for row in history))
        os.replace(log_tmp, out / 'metrics.jsonl')
    else:
        with (out / 'config.json').open('x') as stream:
            json.dump({'variant': variant, **config}, stream, indent=2)
    for epoch in range(start + 1, args.epochs + 1):
        model.train()
        if hasattr(train, 'set_epoch'):
            # Let paired datasets rotate the companion view on restart as well.
            train.set_epoch(epoch)
        if before_epoch:
            before_epoch(model, args, epoch)
        random.seed(args.seed + epoch)
        torch.manual_seed(args.seed + epoch)
        sampler_rng = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                            generator=sampler_rng, pin_memory=device.type == 'cuda')
        total = 0.
        for batch in loader:
            *inputs, target = (tensor.to(device) for tensor in batch)
            optimizer.zero_grad(set_to_none=True)
            loss = backward(model, *inputs, target, objective, args)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * target.shape[0]
        record = {'epoch': epoch, 'loss': total / len(train), 'lr': optimizer.param_groups[0]['lr']}
        if after_epoch:
            # Evaluate and save exactly the state calibrated after the final optimizer step.
            record.update(after_epoch(model, args, epoch))
        scheduler.step()
        improved = False
        if validation is not None and (epoch % args.eval_every == 0 or epoch == args.epochs):
            record.update(evaluate(model, validation, device, lpips_net, args.alpha, args.eval_protocol, args.gt_mean))
            improved = record['psnr'] > best
            best = max(record['psnr'], best)
        history.append(record)
        state = dict(variant=variant, epoch=epoch, config=config, history=history, best_psnr=best, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
        if improved:
            save_checkpoint(state, out / 'best.pt')
        save_checkpoint(state, latest)
        with (out / 'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)
