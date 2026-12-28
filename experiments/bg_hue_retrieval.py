"""Three matched Max/Hue/I2 retrieval experiments on the additive BG backbone."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay, bg_light_prior, bg_relation, runner
from experiments.af_backbone import resize
from experiments.bg_coarse_fine import expand_blocks
from experiments.bg_light_cues import CODE, PRIOR_CHANNELS, LightPrior, mean3
from experiments.bg_texture import remove_block_mean

VARIANT = 'bg_hue_retrieval'
GROUPS = ('retrieve', 'shared', 'decoder')
SOURCES = ('max', 'hue', 'i2')


class Evidence(NamedTuple):
    rgb: torch.Tensor
    hue: torch.Tensor
    candidates: torch.Tensor
    weights: torch.Tensor
    light: torch.Tensor
    features: torch.Tensor


def zero_output(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def second_order(rgb):
    # Avoid a singular sqrt derivative at black without making black positive.
    q = ay.luma(rgb.square())
    return torch.where(q > 0, torch.where(q > 0, q, 1.).sqrt(), 0.)


def contrast(x, reference):
    return (x - reference) / (x + reference).clamp_min(2 * CODE)


class SoftRetrieval(nn.Module):
    """One local query reads three keys at the same pixel. No external bank."""
    def __init__(self):
        super().__init__()
        c = PRIOR_CHANNELS
        # Use a common representation for the three scalar candidates.
        self.embed = nn.Conv2d(1, c, 3, padding=1, padding_mode='replicate')
        self.colour = nn.Conv2d(c, c, 1, bias=False)
        self.query = nn.Conv2d(3 * c, c, 3, padding=1, padding_mode='replicate')
        self.context = nn.Conv2d(3 * c, c, 1, bias=False)
        self.keys = nn.Conv2d(3 * c, 3 * c, 1, groups=3)

    def forward(self, candidates, hue):
        b, _, h, w = candidates.shape
        peak, coloured, rms = candidates.chunk(3, dim=1)
        tokens = torch.cat((self.embed(peak), self.embed(coloured) + self.colour(hue),
                            self.embed(rms)), dim=1)
        tokens = F.silu(tokens)
        # Query sees the concatenation before selection. Each key sees just its source.
        query = self.query(tokens) + self.context(tokens.mean((2, 3), keepdim=True))
        keys = self.keys(tokens).reshape(b, 3, PRIOR_CHANNELS, h, w)
        scores = F.cosine_similarity(query.unsqueeze(1), keys, dim=2, eps=1e-6)
        weights = (scores / .35).softmax(dim=1)
        light = (weights * candidates).sum(dim=1, keepdim=True)
        values = tokens.reshape_as(keys)
        features = (weights.unsqueeze(2) * values).sum(dim=1)
        return weights, light, features


class DecoderGuide(nn.Module):
    """Calibrate I using lightness evidence, then condition HV's keys and values."""
    def __init__(self, channels):
        super().__init__()
        c = PRIOR_CHANNELS
        self.read_light = nn.Conv2d(channels, c, 1, bias=False)
        self.reference = nn.Conv2d(3, c, 3, padding=1, padding_mode='replicate')
        self.adjust = zero_output(nn.Conv2d(c, channels, 1, bias=False))
        self.exposure = nn.Conv2d(channels, c, 1, bias=False)
        self.colour = nn.Conv2d(c, c, 1, bias=False)
        self.condition = zero_output(nn.Conv2d(c, channels, 1, bias=False))

    def forward(self, updated_i, cue):
        # Compare contrast after pooling so all three maps refer to this LCA scale.
        size = updated_i.shape[-2:]
        peak = F.adaptive_avg_pool2d(cue.candidates[:, :1], size)
        light = F.adaptive_avg_pool2d(cue.light, size)
        hue = F.adaptive_avg_pool2d(cue.hue, size)
        gap = contrast(light, mean3(light)) - contrast(peak, mean3(peak))
        reference = self.reference(torch.cat((peak, light, gap), dim=1))
        calibrated = updated_i + self.adjust(self.read_light(updated_i) * reference.tanh())
        # A new residual message for the original HV_LCA, not a second HV attention.
        message = self.condition(self.exposure(calibrated).tanh() * self.colour(hue))
        return calibrated, message


class HueRetrievalCIDNet(bg_relation.RelationCIDNet):
    def __init__(self, group):
        if group not in GROUPS:
            raise ValueError(f'Unknown {VARIANT} group: {group}')
        super().__init__('max_additive')
        self.group = group
        self.prior = LightPrior('hue')
        self.retrieval = SoftRetrieval()
        width = self.IE_block0[1].out_channels
        self.feature_residual = zero_output(nn.Conv2d(PRIOR_CHANNELS, width, 1, bias=False))
        if group != 'retrieve':
            self.fine[0] = nn.Conv2d(3 + PRIOR_CHANNELS, self.fine[0].out_channels, 1)
        if group == 'decoder':
            self.guidance = nn.ModuleDict({
                str(level): DecoderGuide(getattr(self, f'I_LCA{level}').ffn.q.in_channels)
                for level in (4, 6)
            })

    def input_features(self, rgb):
        # The reconstruction residual and its inverse keep the original MaxRGB frame.
        hvi = self.encode_color(rgb, None)
        peak = hvi[:, 2:]
        hue = self.prior(rgb)
        # Share the bounded readout with the original Hue relative-contrast objective.
        coloured = torch.lerp(rgb.amin(1, keepdim=True), peak, self.prior.readout(hue).sigmoid())
        candidates = torch.cat((peak, coloured, second_order(rgb)), dim=1)
        cue = Evidence(rgb, hue, candidates, *self.retrieval(candidates, hue))
        stem = self.encode_intensity_input(rgb, cue.light) + self.feature_residual(cue.features)
        return hvi, stem, cue

    def exchange_with_guide(self, level, hv, light, cue):
        updated = getattr(self, f'I_LCA{level}')(light, hv)
        calibrated, message = self.guidance[str(level)](updated, cue)
        # The original cross-branch source is the incoming light. Zero residuals
        # must reproduce both outputs of the unmodified parallel exchange.
        colour = getattr(self, f'HV_LCA{level}')(hv, light + message)
        return colour, calibrated

    def guided_proposal(self, hvi, stem, cue):
        # Mirror AFBackbone's skip routing. Only exchanges 4 and 6 change.
        hv0, hv, light = self.half_encoder(hvi, stem)
        hv, light, half_skip = self.half_to_quarter(hv, light, None)
        hv, light, skip_hv, skip_i = self.quarter_encoder(hv, light, hvi)
        hv, light = self.HVE_block3(hv), self.IE_block3(light)
        hv, light = self.HV_LCA3(hv, light), self.I_LCA3(light, hv)
        hv, light = self.exchange_with_guide(4, hv, light, cue)
        hv, light = self.quarter_decoder(self.HVD_block3(hv, skip_hv),
                                         self.ID_block3(light, skip_i), hvi)
        hv, light = self.up_to_half(hv, light, half_skip)
        hv, light = self.exchange_with_guide(6, hv, light, cue)
        return self.output_delta(self.HVD_block1(hv, hv0), self.ID_block1(light, stem))

    def shared_correction(self, hvi, draft, cue):
        peak = hvi[:, 2:]
        # Compare the draft against peak in the SAME coordinate. The retrieved
        # lightness is a separate input, never used as a MaxRGB residual origin.
        change = contrast(draft[:, 2:].clamp(0., 1.), peak)
        pooled = F.avg_pool2d(torch.cat((draft, peak, cue.light, change), dim=1), 2)
        delta_hv, delta_i = self.coarse(pooled).split((2, 1), 1)
        delta_i = delta_i + self.coarse_guide(pooled)
        size = draft.shape[-2:]
        light = draft[:, 2:] + (expand_blocks(delta_i) + remove_block_mean(resize(delta_i, size)))
        hv = draft[:, :2] + resize(delta_hv, size)
        detail = self.fine(torch.cat((hv, light, cue.hue), dim=1))
        return torch.cat((hv + detail, light), dim=1)

    def enhance(self, hvi, stem, cue):
        if self.group == 'retrieve':
            return super().enhance(hvi, stem, None, cue.rgb)
        if self.group == 'decoder':
            proposal = self.guided_proposal(hvi, stem, cue)
        else:
            _, *features = self.encode_stages(hvi, stem)
            proposal = self.proposal(*features)
        state = self.shared_correction(hvi, hvi + proposal, cue)
        return self.decode_color(state, None)


def options(parser):
    parser.add_argument('--group', choices=GROUPS, help='Required for train, restored for eval.')
    parser.add_argument('--prior-weight', type=float, default=.01,
                        help='Hue relative-contrast loss. Set to zero to disable.')


def backward(model, low, target, objective, args):
    hvi, stem, cue = model.input_features(low)
    output = model.enhance(hvi, stem, cue)
    loss = sum(objective(model, output, target))
    if args.prior_weight:
        aux = model.prior.auxiliary_loss(cue.hue, low, target)
        loss = loss + args.prior_weight * aux
        bg_relation.accumulate(model.epoch_stats, {
            'prior': torch.stack((aux.detach() * low.size(0), aux.new_tensor(low.size(0))))
        })
    loss.backward()
    record_routes(model, cue.weights.detach())
    return loss.detach()


@torch.no_grad()
def record_routes(model, weights):
    # Per-image means, their second moments and within-image spatial spreads.
    sd, mean = torch.std_mean(weights.float(), dim=(2, 3), unbiased=False)
    near_one = (weights.amax(1) > .95).float().mean((1, 2))[:, None]
    mean = mean.double()
    rows = torch.cat((mean, mean.square(), sd, near_one, torch.ones_like(near_one)), 1)
    bg_relation.accumulate(model.epoch_stats, {'routes': rows.sum(0)})


def after_epoch(model, args, epoch):
    result = bg_light_prior.after_epoch(model, args, epoch)
    stats = model.epoch_stats.pop('routes', None)
    if stats is not None:
        stats = (stats[:-1] / stats[-1]).cpu()
        means, moments, spreads = stats[:-1].chunk(3)
        std = (moments - means.square()).clamp_min(0).sqrt()
        for i, name in enumerate(SOURCES):
            result[f'w_{name}'] = means[i].item()
            result[f'spatial_std_{name}'] = spreads[i].item()
            result[f'image_std_{name}'] = std[i].item()
        result['route_over_95'] = stats[-1].item()
    return result


if __name__ == '__main__':
    runner.main(VARIANT, HueRetrievalCIDNet, backward, options, model_keys=('group',),
                resume_keys=('prior_weight',), setup_run=bg_light_prior.setup_run, after_epoch=after_epoch)
