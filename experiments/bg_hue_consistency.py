"""I2 + Hue, scene-only B vs constrained redistribution of color protection."""
import torch

from experiments import bg_hue_reconstruction as shared
from experiments import bg_light_prior, bg_relation, runner
from experiments.af_backbone import resize
from experiments.hue_consistency import Protection
from experiments.hue_direction import evidence, split_directions
from experiments.hue_region import region, expand

VARIANT = 'bg_hue_consistency'
GROUPS = ('scene_b', 'consistent')


@torch.no_grad()
def protection_observations(model, low, coarse, detail, inward):
    """Measure the two color alternatives in the same ungated I2 coordinate."""
    light = coarse[:, 2:].float()

    def candidate(d):
        state = torch.cat((coarse[:, :2] + d, light), 1)
        return model.decode_color(state, None, apply_gates=False).float()

    first = model.decode_color(coarse, None, apply_gates=False).float()
    full = candidate(detail)
    keep = candidate(detail - expand(inward, detail.shape[-2:]))
    return full, keep, evidence(low, first, full).trust


class HueConsistencyCIDNet(shared.HueBaseCIDNet):
    def __init__(self, group):
        if group not in GROUPS:
            raise ValueError(f'Unknown {VARIANT} group: {group}')
        super().__init__()
        self.group = group
        self.readout = 'model'
        self.protection = Protection(group == 'consistent')

    @torch.no_grad()
    def _record(self, b, field):
        if self.training:
            values = b.double()
            vals = torch.stack((values.sum(), values.square().sum(),
                                field.flatten(1).std(1, unbiased=False).sum(),
                                (field - b).abs().flatten(1).mean(1).sum(),
                                b.new_tensor(b.size(0))))
            bg_relation.accumulate(self.epoch_stats, {'protection': vals})

    def apply_protection(self, low, coarse, detail):
        """Return the corrected HV delta, leaving coarse I2 untouched."""
        if self.readout == 'original':
            return detail
        band = region(detail)
        size = detail.shape[-2:]
        if self.readout == 'fixed075':
            return detail - .25 * expand(band, size)

        inward = split_directions(coarse, band).inward
        full, keep, trust = protection_observations(self, low, coarse, detail, inward)
        b, field = self.protection(low.detach().float(), coarse[:, 2:].detach().float(), full, keep, trust,
                                   self.readout)
        self._record(b, field)
        if self.readout == 'scene' or not self.protection.spatial:
            return detail - b.to(detail.dtype) * expand(inward, size)
        amount = resize(field, band.shape[-2:]).to(inward.dtype)
        return detail - expand(amount * inward, size)

    def fine_state(self, hvi, coarse, beta, low):
        detail = self.fine(torch.cat((hvi, coarse - hvi), 1))
        corrected = self.apply_protection(low, coarse, detail)
        return torch.cat((coarse[:, :2] + corrected, coarse[:, 2:]), 1), None


def options(parser):
    shared.options(parser, GROUPS)
    parser.add_argument('--calibration-only', action='store_true',
                        help='Freeze an I2 + Hue checkpoint and optimize negative RGB PSNR.')
    parser.add_argument('--readout', choices=('model', 'scene', 'no_margin', 'original', 'fixed075'),
                        default='model', help='Override the readout at evaluation only.')


def setup_run(model, args, config, validation):
    if args.command == 'train' and args.readout != 'model':
        raise ValueError('Readout overrides are for evaluation only')
    if args.readout == 'no_margin' and not model.protection.spatial:
        raise ValueError('The exposure margin exists only in consistent')
    if args.calibration_only:
        if args.command != 'train' or not (args.resume or args.init_i2_hue):
            raise ValueError('--calibration-only needs train with --init-i2-hue or --resume')
        # This mode uses its own objective. Avoid allocating an unused VGG.
        args.perceptual_weight = args.ssim_weight = args.edge_weight = 0.
        args.l1_weight = args.hvi_weight = args.prior_weight = 0.
        if args.init_i2_hue:
            if args.init or args.resume:
                raise ValueError('Use --init-i2-hue only on a fresh run without --init')
            model.initialize_from_hue(args.init_i2_hue)
        model.requires_grad_(False)
        model.protection.requires_grad_(True)
        print('Calibration only: negative float RGB PSNR, no GT-mean or auxiliary loss.', flush=True)
    else:
        shared.setup_run(model, args, config, validation)
    model.readout = args.readout


def backward(model, low, target, objective, args):
    if not args.calibration_only:
        return bg_light_prior.backward(model, low, target, objective, args)
    # Calibration scores the actual output protocol. Internal probes never see
    # the evaluation gate. The full-network path above keeps its original loss.
    transform = model.trans
    saved = transform.gated, transform.gated2, transform.alpha
    try:
        transform.gated = args.eval_protocol == 'lolv1'
        transform.gated2 = args.eval_protocol == 'lolv2-real'
        transform.alpha = .8 if transform.gated2 else 1.
        rgb = (model(low) * args.alpha).clamp(0, 1)
    finally:
        transform.gated, transform.gated2, transform.alpha = saved
    loss = 10. * (rgb - target).square().flatten(1).mean(1).clamp_min(1.e-12).log10().mean()
    loss.backward()
    return loss.detach()


def after_epoch(model, args, epoch):
    record = bg_light_prior.after_epoch(model, args, epoch)
    totals = model.epoch_stats.pop('protection', None)
    if totals is not None:
        total, sq, spread, movement, n = totals.tolist()
        record.update(protection_mean=total/n, protection_std=max(0., sq/n-(total/n)**2)**.5,
                      spatial_std=spread/n, spatial_change=movement/n)
    head = model.protection
    record['tau'] = head.log_tau.detach().clamp(-12., 0.).exp().item()
    if head.spatial:
        record.update(exposure_radius=head.radius_logit.detach().sigmoid().item(),
                      local_amount=head.amount_logit.detach().sigmoid().item())
    return record


if __name__ == '__main__':
    runner.main(VARIANT, HueConsistencyCIDNet, backward, options, model_keys=('group',),
                resume_keys=('prior_weight', 'calibration_only'), setup_run=setup_run,
                after_epoch=after_epoch)
