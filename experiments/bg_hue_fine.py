"""Three post-coarse HV readouts for the i2_hue_residual model."""
import torch

from experiments import bg_hue_reconstruction as shared
from experiments import bg_light_prior, runner
from experiments.hue_region import BilateralColor, SelectiveColor, SharedGain, expand, region

VARIANT = 'bg_hue_fine'
HEADS = {'split': SharedGain, 'bilateral': BilateralColor, 'selective': SelectiveColor}
GROUPS = tuple(HEADS)


class HueFineCIDNet(shared.HueBaseCIDNet):
    def __init__(self, group):
        if group not in HEADS:
            raise ValueError(f'Unknown {VARIANT} group: {group}')
        super().__init__()
        self.group = group
        self.calibration = HEADS[group]()
        self.readout = 'learned'
        self._gain_stats = None

    def fine_state(self, hvi, coarse, beta, low):
        # Keep the old fine.* weights. Replace how its HV proposal is composed
        # with the coarse image. The coarse I passes through without any change.
        detail = self.fine(torch.cat((hvi, coarse - hvi), 1))
        if self.readout != 'original':
            band = region(detail)
            if self.readout == 'fixed075':
                scale, shift = .75, None
            else:
                scale, shift = self.calibration(hvi, coarse, detail, band, self.radius)
                if self.training:
                    self._record(scale, shift, band)
            # detail = (detail - U(band)) + U(band). Edit only the second term.
            change = (scale - 1.) * band
            if shift is not None:
                change = change + shift
            detail = detail + expand(change, detail.shape[-2:])
        return torch.cat((coarse[:, :2] + detail, coarse[:, 2:]), 1), None

    @torch.no_grad()
    def _record(self, scale, shift, band):
        # Aggregate on device. No retained feature tensors or per-step CPU sync.
        a = scale.float().expand_as(band[:, :1])
        spatial_std = a.flatten(1).std(1, unbiased=False).mean()
        offset = shift.float().abs().mean() if shift is not None else a.new_zeros(())
        n = a.size(0)
        update = torch.stack((a.mean(), spatial_std, offset, a.new_ones(()))) * n
        self._gain_stats = update if self._gain_stats is None else self._gain_stats + update

    def freeze_base(self):
        self.requires_grad_(False)
        self.calibration.requires_grad_(True)


def options(parser):
    shared.options(parser, GROUPS)
    parser.add_argument('--calibration-only', action='store_true',
                        help='Freeze the loaded base. Use --init-i2-hue for fresh runs.')
    parser.add_argument('--readout', choices=('learned', 'original', 'fixed075'), default='learned',
                        help='At eval compare the trained head with two fixed readouts.')


def setup_run(model, args, config, validation):
    if args.command == 'train' and args.readout != 'learned':
        raise ValueError('--readout original/fixed075 is for evaluation only')
    if args.calibration_only and (args.command != 'train' or not (args.resume or args.init_i2_hue)):
        raise ValueError('--calibration-only needs train with --init-i2-hue or --resume')
    shared.setup_run(model, args, config, validation)
    if args.calibration_only:
        model.freeze_base()
        print('Frozen I2 + Hue base. Updating only the regional color head.', flush=True)
    model.readout = args.readout
    print(f'HV regional calibration: {model.group}, readout={model.readout}', flush=True)


def after_epoch(model, args, epoch):
    record = bg_light_prior.after_epoch(model, args, epoch)
    if model._gain_stats is not None:
        mean, spread, shift, count = model._gain_stats.tolist()
        record.update(gain_mean=mean/count, gain_spatial_std=spread/count, shift_abs=shift/count)
        model._gain_stats = None
    return record


if __name__ == '__main__':
    runner.main(VARIANT, HueFineCIDNet, bg_light_prior.backward, options,
                model_keys=('group',), resume_keys=('prior_weight', 'calibration_only'),
                setup_run=setup_run, after_epoch=after_epoch)
