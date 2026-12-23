"""E3–E6: compare direct composition with direction-conditioned LCA2 on BG Local."""
import warnings
from functools import partial

import torch

from experiments import ay, bg_brightness, bg_local, bg_local_structure
from experiments.bg_local_response import coordinate_response
from experiments.geometry_axis import geometry_gate
from experiments.response_attention import response_cab
from experiments.runner import main
from experiments.structure_axis import alignment_loss

VARIANT = 'bg_local_geometry'
SCHEMES = ('e3', 'e4', 'e5', 'e6')
RESUME_KEYS = (*bg_local.RESUME_KEYS, *bg_local_structure.AXIS_KEYS, 'scheme')
METRICS = ('beta_mean', 'local_shift', 'gate_mean', 'gate_peak', 'active_fraction', 'loss_structure',
           'valid_windows', 'draft_out_fraction', 'floor_fraction')


class GeometryLocalCIDNet(bg_local_structure.StructureLocalCIDNet):
    """Use one image coordinate for the transform; window coordinates guide LCA2 only."""

    def __init__(self):
        super().__init__()
        self.scheme = 'e5'

    def guidance(self, rgb, hvi, beta, *, with_gate=False):
        # Unlike E1, E6 deliberately leaves the local selector trainable when the
        # image coordinate is fixed. This isolates the image predictor in E5/E6.
        guide, global_direction = self.axis(
            rgb, hvi, self.radius(hvi[:, 2:]), beta, self.intensity_order,
            adaptive=self.structure_axis == 'local', temperature=self.structure_temperature,
            return_global=True,
        )
        if not with_gate:
            return guide
        if self.scheme == 'e3':
            _, gate = coordinate_response(hvi, rgb, self.intensity_order)
        else:
            gate = geometry_gate(global_direction, guide.direction, guide.parallel.shape[-2:])
        return guide, gate

    def exchange_geometry(self, hv, light, hvi, *, guide, gate):
        color, intensity = self.HV_LCA2, self.I_LCA2
        extra_q = extra_kv = None
        if self.scheme == 'e4':
            # Only change how channel affinities are estimated. No chroma injection.
            q_source = kv_source = hv
        else:
            p, r = guide.parallel, guide.residual
            if self.scheme == 'e3':
                # Original Structure projections, common to both Response groups.
                parts = torch.cat((p, r), dim=1)
            else:
                # Split the columns of the existing bias-free 1x1 adapters by
                # masking the other half. No extra Q/K/V or projection parameters.
                parts = torch.cat((p, torch.zeros_like(r)), dim=1)
                other = torch.cat((torch.zeros_like(p), r), dim=1)
                extra_q = color.norm(hv + self.query_shift(other))
                extra_kv = intensity.norm(hv + self.kv_shift(other))
            q_source = hv + self.query_shift(parts)
            kv_source = hv + self.kv_shift(parts)

        # In HV <- I only the chroma query differs. In I <- HV only the chroma
        # keys/values differ. Preserve each CIDNet block's residual convention.
        hv_msg = response_cab(color.ffn, color.norm(q_source), color.norm(light), gate, responsive_x=extra_q)
        i_msg = response_cab(intensity.ffn, intensity.norm(light), intensity.norm(kv_source),
                             gate, responsive_y=extra_kv)
        hv_skip = color.gdfn(color.norm(hv + hv_msg))
        updated = light + i_msg
        i_skip = updated + intensity.gdfn(intensity.norm(updated))
        return hv, light, hv_skip, i_skip

    def estimate_for_gate(self, hvi, stem, beta, rgb, guide, gate):
        exchange = partial(self.exchange_geometry, guide=guide, gate=gate)
        return bg_local.LocalCIDNet.estimate(self, hvi, stem, beta, rgb, quarter_exchange=exchange)

    def estimate_with_guide(self, hvi, stem, beta, rgb):
        guide, gate = self.guidance(rgb, hvi, beta, with_gate=True)
        return self.estimate_for_gate(hvi, stem, beta, rgb, guide, gate), guide, gate


def options(parser):
    bg_local.local_options(parser)
    bg_local_structure.axis_options(parser)
    parser.add_argument('--scheme', choices=SCHEMES, default='e5',
                        help='e3 combined, e4 angle only, e5 split, e6 split with fixed image beta (default 0.5)')


def configure(model, config):
    scheme = config['scheme']
    if scheme not in SCHEMES:
        raise ValueError('Unknown BG Local geometry scheme')
    if scheme == 'e6':
        if config['beta_mode'] not in ('image', 'fixed'):
            raise ValueError('E6 uses a fixed global beta')
        # Keep the effective settings in config.json, checkpoints and resume checks.
        config['beta_mode'] = 'fixed'
        if config.get('fixed_beta') is None:
            config['fixed_beta'] = .5
        if config.get('shuffle_beta'):
            raise ValueError('Cannot shuffle E6 fixed image beta')
    elif config['beta_mode'] != 'image':
        raise ValueError('E3–E5 learn image beta. Use E6 for a fixed image beta.')
    bg_local.configure(model, config)
    bg_local_structure.configure_axis(model, config)
    if (scheme == 'e4' and model.structure_axis == 'local' and config['structure_weight'] == 0
            and config.get('command') != 'eval'):
        # At initialization sin²(angle) is stationary and E4 has no projection path.
        warnings.warn('E4 starts with zero angle and no chroma injection. With --structure-weight 0 '
                      'the local selector can remain inactive.', UserWarning, stacklevel=2)
    model.scheme = scheme
    for module in (model.beta_features, model.beta_out):
        module.requires_grad_(scheme != 'e6')
    for module in (model.query_shift, model.kv_shift):
        module.requires_grad_(scheme != 'e4')
    model.axis.requires_grad_(model.structure_axis == 'local')


def gate_stats(gate):
    """One mean, per-image maximum and diagnostic active fraction per image."""
    return (gate.mean(), gate.amax(dim=(-1, -2)).mean(), (gate > .01).float().mean())


class GeometryTraining:
    def before_epoch(self, model, args, epoch):
        self.totals = None
        self.seen = 0

    def backward(self, model, low, small, target, objective, args):
        hvi, stem, beta, rgb = model.input_features(low, small)
        est, guide, gate = model.estimate_with_guide(hvi, stem, beta, rgb)
        loss = bg_local.local_loss(model, est, beta, target, objective, args)
        auxiliary = coverage = loss.new_zeros(())
        if args.structure_weight:
            auxiliary, coverage = alignment_loss(guide.direction, low, target, args.structure_target,
                                                 return_coverage=True)
            loss = loss + args.structure_weight * auxiliary
        loss.backward()
        with torch.no_grad():
            shift = (guide.beta - beta.flatten(1).unsqueeze(2)).abs().mean()
            # The unclamped draft is an intermediate residual prediction. Report
            # excursions separately from low intensity after coarse correction.
            outside = ((est.draft < 0) | (est.draft > 1)).float().mean()
            floored = (est.prior < bg_local.FLOOR).float().mean()
            stats = torch.stack((beta.mean(), shift, *gate_stats(gate), auxiliary, coverage,
                                 outside, floored)) * len(low)
            self.totals = stats if self.totals is None else self.totals + stats
            self.seen += len(low)
        return loss.detach()

    def after_epoch(self, model, args, epoch):
        return dict(zip(METRICS, (self.totals / self.seen).tolist()))


if __name__ == '__main__':
    training = GeometryTraining()
    main(VARIANT, GeometryLocalCIDNet, training.backward, options, configure=configure,
         resume_keys=RESUME_KEYS, train_dataset=ay.ContextCrops,
         evaluation_predictor=bg_brightness.evaluation_predictor,
         init_variant=(bg_local.VARIANT, bg_local.LocalCIDNet),
         before_epoch=training.before_epoch, after_epoch=training.after_epoch)
