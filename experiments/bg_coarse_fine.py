"""Use complementary observations for regional and local BG intensity correction."""
import math
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay, bg_brightness, bg_exposure, bg_exposure_symmetric
from experiments.bg_texture import remove_block_mean
from experiments.bg_upgrade import directional_pairs
from experiments.runner import main

VARIANT = 'bg_coarse_fine'
LOG_EPSILON = 1. / 255.
MAX_LOG_GAIN = math.log(32.)
FINE_OBSERVATION_CHANNELS = 9
RESUME_KEYS = (*bg_brightness.RESUME_KEYS, 'correction_mode', 'correction_guidance', 'residual_space',
               'affinity_target', 'log_affinity_temperature', 'no_feature_propagation', 'no_mean_correction',
               'no_fine_projection', 'coarse_loss_weight', 'fine_gradient_weight')


class CorrectionGuide(NamedTuple):
    decoder: bg_exposure_symmetric.DecoderGuide
    mean: torch.Tensor | None = None
    disagreement: torch.Tensor | None = None


class CorrectionEstimate(NamedTuple):
    state: torch.Tensor
    proposal: torch.Tensor
    coarse: torch.Tensor | None = None
    coarse_full: torch.Tensor | None = None
    fine: torch.Tensor | None = None


def expand_blocks(tensor):
    return F.interpolate(tensor, scale_factor=2, mode='nearest')


def detail_observations(intensity, disagreement):
    """Keep direction, energy and agreement separate in each orientation."""
    cues = [disagreement]
    for first, second in directional_pairs(intensity):
        energy = (first.square() + second.square()) * 0.5
        local_energy = F.avg_pool2d(energy, 3, stride=1, padding=1, count_include_pad=False)
        local_product = F.avg_pool2d(first * second, 3, stride=1, padding=1, count_include_pad=False)
        agreement = local_product / (local_energy + 1e-6)
        cues.extend(((first + second) * 0.5, local_energy, agreement))
    return expand_blocks(torch.cat(cues, 1))


def intensity_adapter(in_channels):
    output = nn.Conv2d(16, 1, 1)
    nn.init.zeros_(output.weight)
    nn.init.zeros_(output.bias)
    return nn.Sequential(nn.Conv2d(in_channels, 16, 3, padding=1), nn.SiLU(), output)


def required_correction(draft, target, space):
    if space == 'additive':
        return target - draft
    return (target + LOG_EPSILON).log() - (draft.clamp_min(0.) + LOG_EPSILON).log()


def apply_correction(draft, correction, space):
    if space == 'additive':
        return draft + correction
    positive = draft.clamp_min(0.)
    # expm1 preserves the exact identity for a zero log gain.
    gain_delta = torch.expm1(correction.clamp(-MAX_LOG_GAIN, MAX_LOG_GAIN))
    return positive + (positive + LOG_EPSILON) * gain_delta


class CoarseFineCIDNet(bg_brightness.BrightnessCIDNet):
    def __init__(self):
        super().__init__()
        self.coarse_guide = intensity_adapter(6 + 3)
        self.fine_guide = intensity_adapter(6 + FINE_OBSERVATION_CHANNELS)
        self.correction_mode = 'split'
        self.correction_guidance = 'both'
        self.residual_space = 'additive'
        self.preserve_coarse_mean = True
        self.project_fine = True

    def half_to_quarter(self, hv, light, guide):
        if self.ablation == 'no_observations':
            hv, light, (decoder, logits) = super().half_to_quarter(hv, light, guide)
            return hv, light, (CorrectionGuide(decoder), logits)

        first, second = self.half_evidence(*guide)
        hv, light, (decoder, logits) = self.encode_with_observations(
            hv, light, first, second, self.direction_features(*guide))
        mean = disagreement = None
        if self.correction_mode != 'legacy' and self.ablation != 'no_heads':
            if self.correction_mode != 'fine-only' and self.correction_guidance in ('both', 'coarse'):
                mean = (first + second) * 0.5
            if self.correction_mode != 'coarse-only' and self.correction_guidance in ('both', 'fine'):
                disagreement = (first - second).abs() * 0.5
        return hv, light, (CorrectionGuide(decoder, mean, disagreement), logits)

    def predict_coarse(self, hvi, proposal, mean, logits):
        pooled = F.avg_pool2d(torch.cat((hvi, proposal), 1), 2)
        coarse_chroma, coarse_light = self.coarse(pooled).split((2, 1), 1)
        if mean is None:
            mean = torch.zeros_like(pooled[:, :3])
        coarse_light = coarse_light + self.coarse_guide(torch.cat((pooled, mean), 1))
        coarse = torch.cat((coarse_chroma, coarse_light), 1)
        full_chroma, full_light = self.upsample_coarse(coarse, hvi.shape[-2:], logits).split((2, 1), 1)
        if self.preserve_coarse_mean:
            full_light = expand_blocks(coarse_light) + remove_block_mean(full_light)
        return coarse_light, full_chroma, full_light

    def predict_fine(self, hvi, coarse_state, disagreement):
        inputs = torch.cat((hvi, coarse_state - hvi), 1)
        fine_chroma, fine_light = self.fine(inputs).split((2, 1), 1)
        if disagreement is None:
            cues = hvi.new_zeros((hvi.size(0), FINE_OBSERVATION_CHANNELS, *hvi.shape[-2:]))
        else:
            cues = detail_observations(hvi[:, 2:], disagreement)
        fine_light = fine_light + self.fine_guide(torch.cat((inputs, cues), 1))
        if self.project_fine:
            fine_light = remove_block_mean(fine_light)
        return fine_chroma, fine_light

    def restore_coarse_fine(self, hvi, hv, light, half_skip, full_skip):
        guide, logits = half_skip
        if self.correction_mode == 'legacy' or self.ablation == 'no_heads':
            state, proposal = super().restore_with_proposal(hvi, hv, light, (guide.decoder, logits), full_skip)
            return CorrectionEstimate(state, proposal)

        proposal = self.proposal(hv, light, guide.decoder, full_skip)
        chroma, draft = (hvi + proposal).split((2, 1), 1)
        coarse = None
        if self.correction_mode == 'fine-only':
            coarse_full = torch.zeros_like(draft)
        else:
            coarse, coarse_chroma, coarse_full = self.predict_coarse(hvi, proposal, guide.mean, logits)
            chroma = chroma + coarse_chroma

        current = apply_correction(draft, coarse_full, self.residual_space)
        fine = None
        if self.correction_mode != 'coarse-only':
            coarse_state = torch.cat((chroma, current), 1)
            fine_chroma, fine = self.predict_fine(hvi, coarse_state, guide.disagreement)
            chroma = chroma + fine_chroma
            current = apply_correction(draft, coarse_full + fine, self.residual_space)
        return CorrectionEstimate(torch.cat((chroma, current), 1), proposal, coarse, coarse_full, fine)

    def restore_with_proposal(self, hvi, hv, light, half_skip, full_skip):
        estimate = self.restore_coarse_fine(hvi, hv, light, half_skip, full_skip)
        return estimate.state, estimate.proposal


def fine_gradient_loss(prediction, target):
    terms = []
    for (left, right), (target_left, target_right) in zip(bg_exposure.neighboring_pairs(prediction),
                                                         bg_exposure.neighboring_pairs(target)):
        terms.append(F.l1_loss(right - left, target_right - target_left))
    return torch.stack(terms).mean()


def backward(model, low, small, target, objective, args):
    hvi, stem, beta, rgb = model.input_features(low, small)
    stages = model.encode_stages(hvi, stem, skip_guide=(rgb, beta))
    _, logits = stages[3]
    estimate = model.restore_coarse_fine(*stages)
    loss = sum(objective(model, model.decode_color(estimate.state, beta), target))

    with torch.no_grad():
        target_light = model.target_intensity(target, beta.detach())
        draft = hvi[:, 2:] + estimate.proposal[:, 2:]
        target_delta = required_correction(draft, target_light, model.residual_space)
        affinity_space = model.residual_space if args.affinity_target == 'match' else args.affinity_target
        affinity_delta = (target_delta if affinity_space == model.residual_space else
                          required_correction(draft, target_light, affinity_space))
        if model.residual_space == 'log':
            target_delta = target_delta.clamp(-MAX_LOG_GAIN, MAX_LOG_GAIN)

    if logits is not None:
        temperature = args.log_affinity_temperature if affinity_space == 'log' else args.affinity_temperature
        loss = loss + args.affinity_weight * bg_exposure.affinity_loss(logits, affinity_delta, temperature)
    if args.region_mean_weight:
        loss = loss + args.region_mean_weight * F.smooth_l1_loss(
            F.avg_pool2d(estimate.state[:, 2:], 4), F.avg_pool2d(target_light, 4), beta=0.05)
    if args.preclamp_i_weight:
        loss = loss + args.preclamp_i_weight * F.smooth_l1_loss(estimate.state[:, 2:], target_light)
    if estimate.coarse is not None and args.coarse_loss_weight:
        loss = loss + args.coarse_loss_weight * F.smooth_l1_loss(
            estimate.coarse, F.avg_pool2d(target_delta, 2), beta=0.05)
    if estimate.fine is not None and args.fine_gradient_weight:
        fine_target = target_delta - estimate.coarse_full.detach()
        if model.project_fine:
            fine_target = remove_block_mean(fine_target)
        loss = loss + args.fine_gradient_weight * fine_gradient_loss(estimate.fine, fine_target)
    loss.backward()
    return loss.detach()


def options(parser):
    bg_brightness.options(parser)
    parser.add_argument('--correction-mode', choices=('legacy', 'split', 'coarse-only', 'fine-only'), default='split')
    parser.add_argument('--correction-guidance', choices=('none', 'coarse', 'fine', 'both'), default='both')
    parser.add_argument('--residual-space', choices=('additive', 'log'), default='additive')
    parser.add_argument('--affinity-target', choices=('match', 'additive', 'log'), default='match')
    parser.add_argument('--log-affinity-temperature', type=float, default=0.25)
    parser.add_argument('--no-feature-propagation', action='store_true', help='Keep affinity for coarse upsampling only')
    parser.add_argument('--no-mean-correction', action='store_true', help='Use the original coarse upsampling')
    parser.add_argument('--no-fine-projection', action='store_true', help='Allow block-mean intensity in the fine head')
    parser.add_argument('--coarse-loss-weight', type=float, default=0.1)
    parser.add_argument('--fine-gradient-weight', type=float, default=0.05)
    parser.add_argument('--init-bg', type=Path, help='Warm start from a bg_brightness or bg_exposure_symmetric checkpoint')


def configure(model, config):
    bg_brightness.configure(model, config)
    for key in ('coarse_loss_weight', 'fine_gradient_weight'):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    temperature = config['log_affinity_temperature']
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('--log-affinity-temperature must be finite and positive')
    if config['correction_mode'] == 'legacy' and config['residual_space'] == 'log':
        raise ValueError('--residual-space log requires the new correction heads')
    if config.get('init_bg') and (config.get('init') or config.get('resume')):
        raise ValueError('--init-bg is mutually exclusive with --init and --resume')
    model.correction_mode = config['correction_mode']
    model.correction_guidance = config['correction_guidance']
    model.residual_space = config['residual_space']
    model.propagate_features = not config['no_feature_propagation']
    model.preserve_coarse_mean = not config['no_mean_correction']
    model.project_fine = not config['no_fine_projection']


def initialize_from_bg(model, args):
    if args.init_bg is None:
        return
    checkpoint = torch.load(args.init_bg, map_location='cpu')
    if checkpoint.get('variant') not in (bg_brightness.VARIANT, 'bg_exposure_symmetric'):
        raise ValueError('--init-bg expects a bg_brightness or bg_exposure_symmetric checkpoint')
    result = model.load_state_dict(checkpoint['model'], strict=False)
    new_keys = {key for key in model.state_dict() if key.startswith(('coarse_guide.', 'fine_guide.'))}
    if set(result.missing_keys) != new_keys or result.unexpected_keys:
        raise ValueError(f'Incompatible BG checkpoint: {result}')
    print(f"Initialized shared weights from {checkpoint['variant']}: {args.init_bg}", flush=True)


if __name__ == '__main__':
    main(VARIANT, CoarseFineCIDNet, backward, options, configure=configure, resume_keys=RESUME_KEYS,
         train_dataset=ay.ContextCrops, evaluation_predictor=bg_brightness.evaluation_predictor,
         prepare_train=initialize_from_bg)
