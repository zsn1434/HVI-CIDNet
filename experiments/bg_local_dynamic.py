"""Condition BG Local's five active intensity updates on the image beta predictor."""
import torch
from torch import nn

from experiments import ay, bg_brightness, bg_local, bg_local_rms
from experiments.runner import main

VARIANT = 'bg_local_dynamic'
CONDITIONS = ('joint', 'beta', 'features')
RESUME_KEYS = (*bg_local.RESUME_KEYS, 'equal_weights', 'condition_mode', 'modulation_strength')


class DynamicLocalCIDNet(bg_local.LocalCIDNet):
    """Share one channel gate per scale across the existing I_LCA updates."""

    def __init__(self):
        super().__init__()
        self.condition_mode = 'joint'
        self.modulation_strength = .1
        self.modulators = nn.ModuleDict()
        for block in (self.I_LCA1, self.I_LCA2, self.I_LCA3):
            channels = block.ffn.q.in_channels
            projection = nn.Conv2d(self.beta_out.in_channels + 1, channels, 1, bias=False)
            nn.init.zeros_(projection.weight)
            self.modulators[str(channels)] = projection

    def input_features(self, rgb, small=None, *, beta=None):
        # For crop training, small is the thumbnail of the entire low-light frame.
        small = ay.thumbnail(rgb) if small is None else small
        context = self.beta_features(small)
        if beta is None:
            beta = self.beta_out(context).sigmoid() if self.beta_mode == 'image' else self.beta(small)
        else:
            beta = torch.as_tensor(beta, device=context.device, dtype=context.dtype).reshape(-1, 1, 1, 1)
        hvi = self.encode_color(rgb, beta)
        stem = self.encode_intensity_input(rgb, hvi[:, 2:])
        return hvi, stem, beta, rgb, context

    def modulation_gains(self, beta, context):
        # Mask unused inputs for ablations without changing parameter shapes.
        beta = beta.expand_as(context[:, :1])
        if self.condition_mode == 'features':
            beta = torch.zeros_like(beta)
        elif self.condition_mode == 'beta':
            context = torch.zeros_like(context)
        condition = torch.cat((context, beta), dim=1)
        return {int(width): self.modulation_strength * projection(condition).tanh()
                for width, projection in self.modulators.items()}

    def estimate(self, hvi, stem, beta, rgb, context):
        gains = self.modulation_gains(beta, context)

        def modulate(before, after):
            # Equivalent to before + (1 + gain) * delta, exactly baseline at zero.
            return after + gains[after.shape[1]] * (after - before)

        return super().estimate(hvi, stem, beta, rgb, modulate=modulate)

    def predict_state(self, hvi, stem, beta, rgb, context):
        return self.estimate(hvi, stem, beta, rgb, context).state

    def enhance(self, hvi, stem, beta, rgb, context):
        return self.decode_color(self.predict_state(hvi, stem, beta, rgb, context), beta)

    def forward_with_beta(self, rgb, beta):
        # For --shuffle-beta keep the current image's 48-dimensional context.
        return self.enhance(*self.input_features(rgb, beta=beta))


def backward(model, low, small, target, objective, args):
    hvi, stem, beta, rgb, context = model.input_features(low, small)
    estimate = model.estimate(hvi, stem, beta, rgb, context)
    loss = bg_local.local_loss(model, estimate, beta, target, objective, args)
    loss.backward()
    return loss.detach()


def options(parser):
    bg_local.local_options(parser)
    parser.add_argument('--equal-weights', action='store_true', help='Use the RMS endpoint in both directions')
    parser.add_argument('--condition-mode', choices=CONDITIONS, default='joint',
                        help='Inputs to the modulation projections only. The coordinate still uses beta.')
    parser.add_argument('--modulation-strength', type=float, default=.1,
                        help='Maximum relative change to each I_LCA update, in [0, 1]')


def configure(model, config):
    bg_local_rms.configure(model, config)
    if config['condition_mode'] not in CONDITIONS:
        raise ValueError('Unknown dynamic condition mode')
    if not 0. <= config['modulation_strength'] <= 1.:
        raise ValueError('--modulation-strength must be in [0, 1]')
    model.equal_weights = config['equal_weights']
    model.condition_mode = config['condition_mode']
    model.modulation_strength = config['modulation_strength']


if __name__ == '__main__':
    main(VARIANT, DynamicLocalCIDNet, backward, options, configure=configure, resume_keys=RESUME_KEYS,
         train_dataset=ay.ContextCrops, evaluation_predictor=bg_brightness.evaluation_predictor,
         init_variant=(bg_local.VARIANT, bg_local.LocalCIDNet))
