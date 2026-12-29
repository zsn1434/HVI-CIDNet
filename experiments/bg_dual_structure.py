"""V4: local intensity adjustment and paired stem updates on BG Hue i2_no_obs."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments import runner
from experiments.bg_hue import NoObservationCIDNet

VARIANT = 'bg_dual_structure'


def local_mean(x, width):
    return F.avg_pool2d(x, width, stride=1, padding=width // 2, count_include_pad=False)


def neighbors(x):
    """Opposite neighbors in the vertical and horizontal directions."""
    padded = F.pad(x, (1, 1, 1, 1), mode='reflect')
    return ((padded[..., 2:, 1:-1], padded[..., :-2, 1:-1]),
            (padded[..., 1:-1, 2:], padded[..., 1:-1, :-2]))


def structure_maps(hvi, radius):
    """Six maps each for light, observed HV and radius-compensated HV."""
    log_i = torch.log1p(32 * hvi[:, 2:])
    var = local_mean(log_i.square(), 5) - local_mean(log_i, 5).square()
    # Keep both the value and the gradient finite for locally constant input.
    std = torch.where(var > 0, torch.where(var > 0, var, 1.).sqrt(), 0.)
    light = [log_i, 5 * (log_i - local_mean(log_i, 3)), 3 * (log_i - local_mean(log_i, 9))]
    light.extend(2 * (a - b).abs() for a, b in neighbors(log_i))
    light.append(4 * std)

    q = 8 * hvi[:, :2]
    raw, compensated = [], []
    for width, scale in ((3, 3), (9, 2)):
        avg_q = local_mean(q, width)
        raw.append(scale * (q - avg_q))
        compensated.append(scale * (q * local_mean(radius, width) - radius * avg_q))
    for (a, b), (ra, rb) in zip(neighbors(q), neighbors(radius)):
        # q = r*u gives ra*rb*(ua-ub) without dividing by any dark pixel's radius.
        raw.append(2 * (a - b).abs().mean(1, keepdim=True))
        compensated.append(2 * (a * rb - b * ra).abs().mean(1, keepdim=True))
    return torch.cat(light, 1), torch.cat(raw, 1), torch.cat(compensated, 1)


def residual_head(inputs, outputs):
    layers = nn.Sequential(nn.Conv2d(inputs, 16, 3, padding=1), nn.SiLU(),
                           nn.Conv2d(16, 8, 3, padding=1), nn.SiLU(), nn.Conv2d(8, outputs, 1))
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return layers


def local_update(response, amplitude):
    """Remove the weighted DC component per image and output channel."""
    axes = (-2, -1)
    dtype = torch.float32 if response.dtype in (torch.float16, torch.bfloat16) else response.dtype
    mass = amplitude.sum(axes, keepdim=True, dtype=dtype)
    dc = (amplitude * response).sum(axes, keepdim=True, dtype=dtype) / mass.clamp_min(1e-7)
    return .12 * amplitude * (response - dc.to(response.dtype))


def stem_update(response, amplitude, conv):
    # Keep the units of each stem channel without giving the head control over its kernel norm.
    scale = conv.weight.detach().flatten(1).norm(dim=1)[None, :, None, None]
    return scale * local_update(response, amplitude)


class DualStructureCIDNet(NoObservationCIDNet):
    """Only the encoder inputs change. The i2_no_obs draft and correction paths stay intact."""

    def __init__(self):
        super().__init__()
        self.group = VARIANT
        self.scalar_head = residual_head(12, 1)
        self.feature_head = residual_head(18, self.IE_block0[-1].out_channels + self.HVE_block0[-1].out_channels)

    def input_features(self, rgb):
        hvi = self.encode_color(rgb, None)
        i = hvi[:, 2:]
        light, raw, compensated = structure_maps(hvi, self.radius(i))
        # Fixed map scaling for every dataset, no calibration pass or running statistics.
        cues = torch.cat((light, raw, 2 * compensated), 1).clamp(-6, 6)
        g = self.scalar_head(cues[:, :12]).tanh()
        adjusted = (i + local_update(g, i)).clamp(0, 1)
        i_stem = self.encode_intensity_input(rgb, adjusted)
        hv_stem = self.HVE_block0(hvi)

        updates = self.feature_head(cues).tanh()
        di, dhv = updates.split((i_stem.size(1), hv_stem.size(1)), dim=1)
        hv_amp = torch.linalg.vector_norm(hvi, dim=1, keepdim=True) / (3 ** .5)
        i_stem = i_stem + stem_update(di, i, self.IE_block0[-1])
        hv_stem = hv_stem + stem_update(dhv, hv_amp, self.HVE_block0[-1])
        return hvi, i_stem, hv_stem

    def enhance(self, hvi, stem, hv_stem):
        stages = self.encode_stages(hvi, stem, hv_stem=hv_stem)
        return self.decode_color(self.restoration_state(*stages), None)

    def initialize_from_no_obs(self, path):
        """Import only a complete BG Hue i2_no_obs model, never its optimizer."""
        source = torch.load(path, map_location='cpu', weights_only=True)
        if source.get('variant') != 'bg_hue' or source.get('config', {}).get('group') != 'i2_no_obs':
            raise ValueError('Expected a bg_hue / i2_no_obs checkpoint for --init-i2-no-obs')
        state = source['model']
        new_heads = {k: v for k, v in self.state_dict().items()
                     if k.startswith(('scalar_head.', 'feature_head.'))}
        if new_heads.keys() & state.keys():
            raise ValueError('An i2_no_obs checkpoint must not contain V4 heads')
        self.load_state_dict({**state, **new_heads}, strict=True)


def options(parser):
    parser.add_argument('--init-i2-no-obs', type=Path,
                        help='Start a new full-model training run from a BG Hue i2_no_obs checkpoint.')


def setup_run(model, args, config, validation):
    if args.init or (args.init_i2_no_obs and (args.resume or args.command != 'train')):
        raise ValueError('Use --init-i2-no-obs only for a new training run. Raw --init is unsupported.')
    if args.command == 'train' and not any((args.l1_weight, args.ssim_weight, args.edge_weight,
                                            args.perceptual_weight)):
        raise ValueError('Enable a reconstruction loss, e.g. --l1-weight 1 when disabling VGG on Real')
    if args.init_i2_no_obs:
        model.initialize_from_no_obs(args.init_i2_no_obs)
        print(f'Initialized from i2_no_obs: {args.init_i2_no_obs}', flush=True)


if __name__ == '__main__':
    runner.main(VARIANT, DualStructureCIDNet, runner.standard_backward, options, setup_run=setup_run)
