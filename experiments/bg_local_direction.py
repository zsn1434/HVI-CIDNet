"""BG Local with an input RGB axis, consistent HVI inversion and optional guided LCA."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments import ay, bg_local, exposure_axis as axis
from experiments.bg_local_response import coordinate_response, weighted_lca
from experiments.runner import main

VARIANT = 'bg_local_direction'
SCHEMES = ('e2', 'e3', 'e4', 'e5', 'e6')
DRIFT_MODES = ('dynamic', 'constant', 'shuffle', 'off')
RESUME_KEYS = ('scheme', 'fixed_beta', 'anchor_window', 'readout_weight', 'drift_mode',
               'local_mode', 'b_source', 'no_orthogonalization', *bg_local.LOSS_KEYS)
METRICS = ('beta_mean', 'floor_fraction', 'axis_floor_fraction', 'clip_fraction',
           'drift_abs', 'gate_mean', 'gate_std', 'readout_loss')
# Avoid an unbounded inverse when a predicted ray is disjoint from the low RGB axis.
MIN_SCALE = 1. / 255.


class StageResponse(NamedTuple):
    ray: torch.Tensor
    drift: torch.Tensor
    gate: torch.Tensor


def unit_peak(rgb):
    peak = rgb.amax(1, keepdim=True)
    return rgb / torch.where(peak > 0, peak, 1.)


def readout_loss(stages, target):
    """Only training sees the target. Supervise directions, not exposure or gates."""
    losses = []
    for stage in stages:
        gt = F.adaptive_avg_pool2d(target.detach(), stage.ray.shape[-2:])
        valid = gt.amax(1, keepdim=True) > 0
        error = (stage.ray - unit_peak(gt)).abs().mean(1, keepdim=True)
        losses.append((error * valid).sum() / valid.sum().clamp_min(1))
    return torch.stack(losses).mean() if losses else target.new_zeros(())


class DirectionLocalCIDNet(bg_local.LocalCIDNet):
    """Keep per-input weights explicit: no batch-dependent state on the module."""

    def __init__(self):
        super().__init__()
        # Retain BG Local's initialization of the common layers for paired seeds.
        del self.beta_features, self.beta_out
        self.beta_mode = 'fixed'
        self.fixed_beta = 1.
        self.scheme = 'e3'
        self.anchor_window = 1
        self.drift_mode = 'off'
        # Reuse each scale's RGB readout in the encoder and decoder. All schemes
        # have the same checkpoint layout, including when loaded before configure().
        self.readouts = nn.ModuleDict()
        for block in (self.HV_LCA1, self.HV_LCA2, self.HV_LCA3):
            width = block.ffn.q.in_channels
            self.readouts[str(width)] = nn.Conv2d(width, 3, 1)
        self.readouts.requires_grad_(False)

    @property
    def coordinate(self):
        if self.scheme == 'e2':
            return 'p'
        return 'blend' if self.scheme == 'e4' or self.fixed_beta != 1. else 'anchor'

    def target_intensity(self, rgb, beta, weights):
        # In E3–6 both reference RGB and the decoder ray use the LOW image's weights.
        return axis.intensity(rgb, weights, beta, self.coordinate)

    def encode_color(self, rgb, beta, weights):
        original = self.trans.HVIT(rgb)
        light = self.target_intensity(rgb, beta, weights)
        color = original[:, :2] * (self.radius(light) / self.radius(original[:, 2:]))
        return torch.cat((color, light), dim=1)

    def input_features(self, rgb, small=None, *, beta=None):
        rgb = bg_local.stable_dtype(rgb)
        weights = axis.axis_weights(rgb, self.anchor_window)
        if beta is None:
            beta = rgb.new_full((len(rgb), 1, 1, 1), self.fixed_beta)
        else:
            if self.coordinate != 'blend':
                raise ValueError('A beta override requires a blended coordinate')
            beta = torch.as_tensor(beta, dtype=rgb.dtype, device=rgb.device).reshape(-1, 1, 1, 1)
            beta = beta.expand(len(rgb), 1, 1, 1)
        hvi = self.encode_color(rgb, beta, weights)
        return hvi, self.encode_intensity_input(rgb, hvi[:, 2:]), beta, rgb, weights

    def forward_with_beta(self, rgb, beta):
        return self.enhance(*self.input_features(rgb, beta=beta))

    def reconstruction(self, state, beta, weights):
        """Return RGB, denominator and unclipped RGB for diagnostics."""
        state = bg_local.stable_dtype(state)
        light = state[:, 2:].clamp(0, 1)
        ray = self.rgb_ray(state[:, :2].clamp(-1, 1) / self.radius(light))
        scale = self.target_intensity(ray, beta, weights)
        raw = light * ray / scale.clamp_min(MIN_SCALE)
        rgb = raw.clamp(0, 1)
        if self.trans.gated2:
            rgb = rgb * self.trans.alpha
        return rgb, scale, raw

    def decode_color(self, state, beta, weights):
        return self.reconstruction(state, beta, weights)[0]

    def local_basis(self, rgb, intensity):
        weights = axis.axis_weights(rgb, self.anchor_window)
        response = axis.coordinate_response(rgb, weights, self.coordinate)
        return bg_local.centered_basis(intensity, response, orthogonal=self.orthogonal)

    def stage_response(self, hv, rgb, weights, mode):
        size = hv.shape[-2:]
        low = F.adaptive_avg_pool2d(rgb, size)
        ref = F.adaptive_avg_pool2d(weights, size)
        # Exponentiate log channel ratios after subtracting the largest logit.
        # The resulting direction has unit peak and carries no predicted intensity.
        logits = bg_local.stable_dtype(self.readouts[str(hv.shape[1])](hv))
        ray = (logits - logits.amax(1, keepdim=True)).exp()
        drift = axis.exposure_drift(unit_peak(low), ray, ref)
        drift = torch.where(low.amax(1, keepdim=True) > 0, drift, 0.)
        # Bounded, symmetric relative change, with no learned threshold.
        gate = -torch.expm1(-drift.abs())
        if mode == 'constant':
            gate = gate.mean((-2, -1), keepdim=True).expand_as(gate)
        elif mode == 'shuffle':
            gate = torch.roll(gate, (size[0] // 2, size[1] // 2), (-2, -1))
        return StageResponse(ray, drift, gate)

    def guided_stages(self, hvi, stem, rgb, weights, mode):
        """Follow AFBackbone's exact skip route. Both updates see pre-exchange features."""
        stages = []

        def exchange(level, hv, light):
            response = self.stage_response(hv, rgb, weights, mode)
            stages.append(response)
            hv_next, _ = weighted_lca(getattr(self, f'HV_LCA{level}'), hv, light, response.gate, 'hv')
            if level == 5:
                return hv_next, light, None
            next_i, message = weighted_lca(getattr(self, f'I_LCA{level}'), light, hv, response.gate, 'i')
            return hv_next, next_i, message

        hv0 = self.HVE_block0(hvi)
        hv, light, _ = exchange(1, self.HVE_block1(hv0), self.IE_block1(stem))
        hv, light, half_skip = self.down_to_quarter(hv, light)
        # LCA2 feeds only the quarter-resolution skip. The bottleneck receives
        # the original tensors. I_LCA5 remains bypassed as in BG Local.
        hv_skip, light_skip, _ = exchange(2, hv, light)
        hv, light, _ = exchange(3, self.HVE_block3(hv), self.IE_block3(light))
        hv, light, _ = exchange(4, hv, light)
        hv, light, _ = exchange(5, self.HVD_block3(hv, hv_skip), self.ID_block3(light, light_skip))
        hv, light = self.up_to_half(hv, light, half_skip)
        hv_next, light_next, message = exchange(6, hv, light)
        est = self.refine_local(hvi, rgb, (hv0, stem), (hv, light), (hv_next, light_next), message)
        return est, stages

    def estimate_with_stages(self, hvi, stem, beta, rgb, weights, *, drift_mode=None):
        mode = self.drift_mode if drift_mode is None else drift_mode
        if mode not in DRIFT_MODES:
            raise ValueError('Unknown drift mode')
        if self.scheme == 'e6' and mode != 'off':
            return self.guided_stages(hvi, stem, rgb, weights, mode)
        exchange = None
        if self.scheme == 'e5':
            # E5 is the original Response control: use its weighted second
            # moment and 3x3 covariance at LCA2 only, with the new input I.
            _, gate = coordinate_response(hvi, rgb, 2.)

            def exchange(hv, light, hvi):
                h, _ = weighted_lca(self.HV_LCA2, hv, light, gate, 'hv')
                i, _ = weighted_lca(self.I_LCA2, light, hv, gate, 'i')
                return hv, light, h, i

        return super().estimate(hvi, stem, beta, rgb, quarter_exchange=exchange), []

    def estimate(self, hvi, stem, beta, rgb, weights):
        return self.estimate_with_stages(hvi, stem, beta, rgb, weights)[0]

    def predict_state(self, hvi, stem, beta, rgb, weights):
        return self.estimate(hvi, stem, beta, rgb, weights).state

    def enhance(self, hvi, stem, beta, rgb, weights):
        return self.decode_color(self.predict_state(hvi, stem, beta, rgb, weights), beta, weights)


def options(parser):
    bg_local.correction_options(parser)
    parser.add_argument('--scheme', choices=SCHEMES, default='e3')
    parser.add_argument('--anchor-window', type=int, default=1, help='Odd box size before axis normalization')
    parser.add_argument('--fixed-beta', type=float, help='Weight of input projection, E4 default 0.5, E5/E6 default 1')
    parser.add_argument('--drift-mode', choices=DRIFT_MODES, help='E6 only, default dynamic')
    parser.add_argument('--readout-weight', type=float, help='E6 normalized RGB supervision (default 0.05)')


def configure(model, config):
    bg_local.configure_correction(model, config)
    scheme, window = config['scheme'], config['anchor_window']
    if scheme not in SCHEMES:
        raise ValueError('Unknown direction scheme')
    if window < 1 or window % 2 == 0 or (scheme == 'e2' and window != 1):
        raise ValueError('Use a positive odd --anchor-window, and 1 for E2')
    beta = config.get('fixed_beta')
    if beta is not None and (scheme not in ('e4', 'e5', 'e6') or not 0 <= beta <= 1):
        raise ValueError('--fixed-beta in [0, 1] is only valid for E4–E6')
    if scheme == 'e4' and beta is None:
        beta = config['fixed_beta'] = .5
    drift, weight = config.get('drift_mode'), config.get('readout_weight')
    if scheme == 'e6':
        drift = config['drift_mode'] = drift or 'dynamic'
        if drift not in DRIFT_MODES:
            raise ValueError('Invalid E6 --drift-mode')
        if weight is None:
            weight = config['readout_weight'] = 0. if drift == 'off' else .05
        if not math.isfinite(weight) or weight < 0 or (drift == 'off' and weight):
            raise ValueError('Require finite --readout-weight >= 0, zero if --drift-mode off')
    elif drift is not None or weight is not None:
        raise ValueError('Only E6 supports --drift-mode and --readout-weight')
    model.scheme = scheme
    model.anchor_window = window
    model.fixed_beta = beta if beta is not None else 1.
    model.drift_mode = drift or 'off'
    model.readouts.requires_grad_(model.drift_mode != 'off')


@torch.no_grad()
def diagnostic_values(beta, est, scale, raw, stages, auxiliary):
    items = [beta.mean(), (est.prior < bg_local.FLOOR).float().mean(), (scale < MIN_SCALE).float().mean(),
             ((raw < 0) | (raw > 1)).float().mean()]
    if stages:
        for statistic in (lambda s: s.drift.abs().mean(), lambda s: s.gate.mean(),
                          lambda s: s.gate.flatten(1).std(1, unbiased=False).mean()):
            items.append(torch.stack([statistic(s) for s in stages]).mean())
    else:
        items.extend([beta.new_zeros(())] * 3)
    return torch.stack([*items, auxiliary.detach()])


class DirectionTraining:
    def before_epoch(self, model, args, epoch):
        self.totals = None
        self.seen = 0

    def backward(self, model, low, small, target, objective, args):
        inputs = model.input_features(low, small)
        _, _, beta, _, weights = inputs
        est, stages = model.estimate_with_stages(*inputs)
        pred, scale, raw = model.reconstruction(est.state, beta, weights)
        loss = sum(objective(model, pred, target))
        with torch.no_grad():
            target_i = model.target_intensity(target, beta, weights)
        loss = bg_local.add_local_losses(loss, est, target_i, args)
        auxiliary = readout_loss(stages, target)
        if stages and args.readout_weight:
            loss = loss + args.readout_weight * auxiliary
        loss.backward()
        metrics = diagnostic_values(beta, est, scale, raw, stages, auxiliary) * len(low)
        self.totals = metrics if self.totals is None else self.totals + metrics
        self.seen += len(low)
        return loss.detach()

    def after_epoch(self, model, args, epoch):
        return dict(zip(METRICS, (self.totals / self.seen).tolist()))


if __name__ == '__main__':
    training = DirectionTraining()
    main(VARIANT, DirectionLocalCIDNet, training.backward, options, configure=configure, resume_keys=RESUME_KEYS,
         train_dataset=ay.ContextCrops, init_variant=(bg_local.VARIANT, bg_local.LocalCIDNet),
         before_epoch=training.before_epoch, after_epoch=training.after_epoch)
