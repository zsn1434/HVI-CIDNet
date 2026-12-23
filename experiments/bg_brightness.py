"""Controlled tests of the intensity coordinate on BG Exposure Symmetric."""
import math

import torch
from torch.utils.data import DataLoader

from experiments import ay, bg, bg_exposure, bg_exposure_symmetric
from experiments.bg_upgrade import directional_evidence
from experiments.runner import main, padded_input

VARIANT = 'bg_brightness'
ORDERS = (0.5, 1., 2., 3., 4.)
BETA_MODES = ('image', 'shared', 'fixed')
INTERPOLATIONS = ('arithmetic', 'geometric')
COORDINATE_KEYS = ('interpolation', 'intensity_order', 'beta_mode', 'fixed_beta')
RESUME_KEYS = (*COORDINATE_KEYS, 'ablation', 'encoder_only',
               'affinity_weight', 'affinity_temperature', 'region_mean_weight', 'preclamp_i_weight')


def channel_moment(rgb, peak, order, *, equal_weights=False):
    """Return (I_r / M)^r, defining the ratio at black as one."""
    # Work with RGB/peak so tiny nonblack pixels keep their ratios.
    nonblack = peak > 0
    ratios = rgb / torch.where(nonblack, peak, 1.)
    if order != 1.:
        if order < 1.:
            # Avoid the singular derivative of x**r at exactly x=0 for r<1.
            positive = ratios > 0
            ratios = torch.where(positive, torch.where(positive, ratios, 1.).pow(order), 0.)
        else:
            ratios = ratios.pow(order)
    moment = ratios.mean(dim=1, keepdim=True) if equal_weights else ay.luma(ratios)
    return torch.where(nonblack, moment, 1.)


def interpolate_light(rgb, peak, beta, order, interpolation, *, equal_weights=False):
    """Evaluate the homogeneous coordinate for nonnegative RGB."""
    if order == 1. and interpolation == 'arithmetic' and not equal_weights:
        return torch.lerp(peak, ay.luma(rgb), beta)
    moment = channel_moment(rgb, peak, order, equal_weights=equal_weights)
    if interpolation == 'arithmetic':
        return torch.lerp(peak, peak * moment.pow(1. / order), beta)
    return peak * (moment.log() * (beta / order)).exp()


class PowerMeanCoordinate:
    """Share the same forward and inverse coordinate with observation-free models."""
    equal_weights = False

    def __init__(self):
        super().__init__()
        self.intensity_order = 2.
        self.interpolation = 'geometric'
        self.fixed_beta = 0.5

    def beta(self, small):
        if self.beta_mode == 'fixed':
            return small.new_full((small.shape[0], 1, 1, 1), self.fixed_beta)
        return super().beta(small)

    def encode_light(self, rgb, peak, beta):
        return interpolate_light(rgb, peak, beta, self.intensity_order, self.interpolation,
                                 equal_weights=self.equal_weights)

    def target_intensity(self, rgb, beta):
        return self.encode_light(rgb, rgb.amax(1, keepdim=True), beta)

    def ray_scale(self, ray, beta):
        if self.intensity_order == 1. and self.interpolation == 'arithmetic' and not self.equal_weights:
            return super().ray_scale(ray, beta)
        # The HSV ray has max(R,G,B)=1. By homogeneity, RGB = I * ray / I(ray).
        return self.target_intensity(ray, beta)

    def forward_with_beta(self, rgb, beta):
        hvi = self.encode_color(rgb, beta)
        stem = self.encode_intensity_input(rgb, hvi[:, 2:])
        return self.enhance(hvi, stem, beta, rgb)


class BrightnessCIDNet(PowerMeanCoordinate, bg_exposure_symmetric.SymmetricExposureCIDNet):
    def half_evidence(self, rgb, beta):
        return bg.complementary_views(rgb, beta, self.target_intensity)

    def direction_features(self, rgb, beta):
        return directional_evidence(rgb, beta, self.target_intensity)


def coordinate_options(parser, interpolations=INTERPOLATIONS):
    parser.add_argument('--interpolation', choices=interpolations, default='geometric')
    parser.add_argument('--intensity-order', type=float, choices=ORDERS, default=2.)
    parser.add_argument('--beta-mode', choices=BETA_MODES, default='image')
    parser.add_argument('--fixed-beta', type=float, help='Required for fixed beta; use 1 for I = I_r')
    parser.add_argument('--shuffle-beta', action='store_true', help='Evaluation only: reassign image beta predictions')


def options(parser):
    bg_exposure_symmetric.options(parser)
    coordinate_options(parser)


def configure_coordinate(model, config):
    mode = config['beta_mode']
    fixed_beta = config.get('fixed_beta')
    if mode == 'fixed':
        if fixed_beta is None or not math.isfinite(fixed_beta) or not 0 <= fixed_beta <= 1:
            raise ValueError('--beta-mode fixed requires --fixed-beta in [0, 1]')
    elif fixed_beta is not None:
        raise ValueError('--fixed-beta requires --beta-mode fixed')
    if config.get('shuffle_beta') and config.get('command') == 'train':
        raise ValueError('--shuffle-beta is only available for evaluation')
    model.beta_mode = mode
    model.fixed_beta = fixed_beta
    model.intensity_order = config['intensity_order']
    model.interpolation = config['interpolation']


def configure(model, config):
    bg_exposure_symmetric.configure(model, config)
    configure_coordinate(model, config)
    if model.ablation == 'no_beta':
        model.beta_mode = 'max'


@torch.inference_mode()
def shuffled_betas(model, pairs, device, seed):
    if model.beta_mode != 'image':
        raise ValueError('--shuffle-beta needs a checkpoint trained with image beta')
    if len(pairs) < 2:
        raise ValueError('--shuffle-beta needs at least two evaluation images')
    betas = torch.cat([model.beta(ay.thumbnail(padded_input(low.to(device))))
                       for low, _ in DataLoader(pairs, batch_size=1)])
    order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(seed))
    sources = torch.empty_like(order)
    sources[order] = order.roll(1)
    return betas[sources.to(device)], sources.tolist()


def evaluation_predictor(model, pairs, device, args):
    if not args.shuffle_beta:
        return None
    betas, _ = shuffled_betas(model, pairs, device, args.seed)
    return lambda low, index: model.forward_with_beta(low, betas[index:index + 1])


if __name__ == '__main__':
    training = bg_exposure.ExposureTraining()
    main(VARIANT, BrightnessCIDNet, training.backward, options, configure=configure,
         resume_keys=RESUME_KEYS, train_dataset=ay.ContextCrops, evaluation_predictor=evaluation_predictor,
         init_variant=('bg_exposure_symmetric', bg_exposure_symmetric.SymmetricExposureCIDNet))
