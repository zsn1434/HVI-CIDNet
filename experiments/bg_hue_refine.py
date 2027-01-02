"""Four independent I2 + Hue experiments on fine chroma and coarse exposure."""
import math

import torch

from experiments import bg_hue_reconstruction as shared
from experiments import bg_light_prior, bg_relation, runner
from experiments.bg_hue_consistency import protection_observations
from experiments.hue_consistency import Protection
from experiments.hue_direction import split_directions
from experiments.hue_refine import (DualChroma, directional_gains, exposure_loss,
                                    scene_field, weighted_mean)
from experiments.hue_region import SelectiveColor, expand, region
from experiments.hue_scene_pairs import ScenePairs

VARIANT = 'bg_hue_refine'
READOUTS = {
    'dual_chroma': ('model', 'region_only', 'detail_only'),
    'selective_direction': ('model', 'original', 'mean', 'roll'),
    'exposure_consistency': ('model',),
    'scene_selective': ('model', 'original', 'scene', 'roll'),
}
GROUPS = tuple(READOUTS)


def shift_half(x):
    return torch.roll(x, (x.size(-2) // 2, x.size(-1) // 2), dims=(-2, -1))


class HueRefineCIDNet(shared.HueBaseCIDNet):
    def __init__(self, group):
        if group not in GROUPS:
            raise ValueError(f'Unknown {VARIANT} group: {group}')
        super().__init__()
        self.group = group
        self.readout = 'model'
        if group == 'dual_chroma':
            self.dual = DualChroma(self.fine[-1])
        elif group == 'selective_direction':
            self.selector = SelectiveColor(outputs=3)
        elif group == 'scene_selective':
            self.protection = Protection(spatial=False)
            self.selector = SelectiveColor()

    def initialize_from_hue(self, path):
        super().initialize_from_hue(path)
        if self.group == 'dual_chroma':
            self.dual.copy_projection(self.fine[-1])

    @torch.no_grad()
    def record(self, **metrics):
        if self.training:
            totals = {}
            for name, x in metrics.items():
                n = x.size(0)
                totals[name] = torch.stack((x.float().mean() * n, x.new_tensor(float(n))))
            bg_relation.accumulate(self.epoch_stats, totals)

    def adjust_directions(self, band, parts, logits):
        gains = directional_gains(logits)
        if self.readout == 'mean':
            gains = [weighted_mean(g, v) for g, v in zip(gains, parts[:3])]
        if self.training:
            self.record(outward_gain=gains[0], inward_gain=gains[1], tangent_gain=gains[2],
                        gain_spatial_std=torch.cat(gains, 1).detach().flatten(2).std(-1, unbiased=False))
        return sum((g - 1.).to(band.dtype) * v for g, v in zip(gains, parts[:3]))

    def adjust_scene(self, low, coarse, detail, inward, logits):
        full, keep, trust = protection_observations(self, low, coarse, detail, inward)
        b, _ = self.protection(low.detach().float(), coarse[:, 2:].detach().float(), full, keep, trust)
        field = b if self.readout == 'scene' else scene_field(b, logits, inward)
        self.record(protection_mean=b, spatial_change=(field - b).abs())
        return -field.to(inward.dtype) * inward

    def chroma_delta(self, hvi, coarse, low, decoder_hv):
        observations = torch.cat((hvi, coarse - hvi), 1)
        if self.group == 'dual_chroma':
            features = self.fine[:-1](observations)
            area, texture, gain = self.dual(features, decoder_hv, self.fine[-1])
            self.record(region_gain=gain, region_abs=area.abs(), texture_abs=texture.abs())
            if self.readout == 'region_only':
                return area
            if self.readout == 'detail_only':
                return texture
            return area + texture

        detail = self.fine(observations)
        if self.group == 'exposure_consistency' or self.readout == 'original':
            return detail
        band = region(detail)
        parts = split_directions(coarse, band)
        logits = self.selector.logits(hvi, coarse, detail, band, self.radius)
        if self.readout == 'roll':
            logits = shift_half(logits)
        if self.group == 'selective_direction':
            change = self.adjust_directions(band, parts, logits)
        else:
            change = self.adjust_scene(low, coarse, detail, parts.inward, logits)
        return detail + expand(change, detail.shape[-2:])

    def coarse_features(self, hvi, stem, beta, low):
        # Same path as AFBackbone.proposal. Keep the last full-size HV features
        # available to the two chroma heads without hooks or a second backbone.
        _, hv, light, half_skip, full_skip = self.encode_stages(hvi, stem)
        hv, light = self.up_to_half(hv, light, half_skip)
        hv, light = self.up_to_full(hv, light, full_skip)
        coarse, _ = self.coarse_state(hvi, self.output_delta(hv, light), beta, low)
        return coarse, hv

    def restore_with_light(self, hvi, stem, beta, low):
        coarse, decoder_hv = self.coarse_features(hvi, stem, beta, low)
        delta = self.chroma_delta(hvi, coarse, low, decoder_hv)
        light = coarse[:, 2:]
        state = torch.cat((coarse[:, :2] + delta, light), dim=1)
        return self.decode_color(state, beta), light

    def predict(self, hvi, stem, beta, low):
        rgb, _ = self.restore_with_light(hvi, stem, beta, low)
        return bg_relation.Result(rgb, beta, None, None)


def train_pairs(args):
    if args.group != 'exposure_consistency':
        return bg_light_prior.train_pairs(args)
    pairs = ScenePairs(args.train_dir, args.crop, seed=args.seed)
    print(f'Exposure pairs: {pairs.paired_count}/{len(pairs)} inputs in '
          f'{pairs.paired_groups} matched training scenes.', flush=True)
    return pairs


def backward(model, low, *args):
    if model.group != 'exposure_consistency':
        return bg_light_prior.backward(model, low, *args)

    peer, valid, target, objective, options = args
    # Only matched peers get a forward pass. Run it first, without retaining
    # activations. Every peer is itself a supervised primary during this epoch.
    with torch.no_grad():
        reference = None
        if options.exposure_weight and valid.any():
            reference = model.coarse_features(*model.input_features(peer[valid]))[0][:, 2:]
    inputs, features = model.with_prior(low)
    rgb, primary = model.restore_with_light(*inputs)
    loss = bg_light_prior.training_loss(model, low, features, rgb, target, objective, options)
    if reference is not None:
        consistency = exposure_loss(primary[valid], reference)
        # Keep the strength per primary the same for mixed and single-view batches.
        loss = loss + options.exposure_weight * valid.float().mean() * consistency
        model.record(exposure_loss=consistency.detach().expand(reference.size(0)))
    model.record(pair_fraction=valid.float())
    loss.backward()
    return loss.detach()


def after_epoch(model, args, epoch):
    record = bg_light_prior.after_epoch(model, args, epoch)
    for name, stats in model.epoch_stats.items():
        total, n = stats.tolist()
        record[name] = total / n
    model.epoch_stats.clear()
    if model.group == 'scene_selective':
        record['tau'] = model.protection.log_tau.detach().clamp(-12., 0.).exp().item()
    return record


def options(parser):
    shared.options(parser, GROUPS)
    parser.add_argument('--exposure-weight', type=float, default=.1,
                        help='Weight of coarse I2 matching in exposure_consistency only.')
    parser.add_argument('--readout', choices=sorted(set().union(*READOUTS.values())), default='model',
                        help='Optional same-checkpoint ablation at evaluation.')


def setup_run(model, args, config, validation):
    if not math.isfinite(args.exposure_weight) or args.exposure_weight < 0:
        raise ValueError('--exposure-weight must be finite and nonnegative')
    if args.command == 'train' and args.readout != 'model':
        raise ValueError('Readout overrides are for evaluation only')
    if args.readout not in READOUTS[model.group]:
        raise ValueError(f'{model.group} supports --readout {READOUTS[model.group]}')
    shared.setup_run(model, args, config, validation)
    model.readout = args.readout


if __name__ == '__main__':
    runner.main(VARIANT, HueRefineCIDNet, backward, options, model_keys=('group',),
                resume_keys=('prior_weight', 'exposure_weight'), train_dataset=train_pairs,
                setup_run=setup_run, after_epoch=after_epoch)
