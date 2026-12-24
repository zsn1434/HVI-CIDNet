"""Online Global plus shared regional matching and separate CAB interventions at every active LCA."""
import torch
from torch import nn

from experiments import bg_local_response_memory as memory
from experiments import bg_local_response_online as online
from experiments import runner
from experiments.bg_local_response import weighted_lca
from experiments.memory_retrieval import patches


VARIANT = 'bg_local_response_all_lca'
# Stable channel order in checkpoints. AFBackbone never consumes I_LCA5.
SITES = tuple(f'{branch}_LCA{level}' for level in range(1, 7)
              for branch in ('I', 'HV') if (level, branch) != (5, 'I'))
DOWNSAMPLE = {1: 2, 2: 4, 3: 8, 4: 8, 5: 4, 6: 2}


def interventions(ref):
    """Consecutive rows are the weak/strong pair for a single message."""
    eye = torch.eye(len(SITES), device=ref.device, dtype=ref.dtype)
    return torch.stack((1. - .1 * eye, 1. + .1 * eye), 1).flatten(0, 1)


class AllLCACIDNet(online.OnlineResponseCIDNet):
    probe_sites = SITES

    def __init__(self):
        super().__init__()
        self.probe_batch = 4
        self.local_strength = nn.Parameter(torch.zeros(len(SITES)))
        self.scale_totals = None

    def coefficients_by_site(self):
        # Unit slope at initialization. A centered vote is bounded by two,
        # so the message stays within the range measured during collection.
        return .05 * (20. * self.local_strength).tanh() * self.memory_strength

    def local_scales(self, rgb, vote, boxes):
        """One nearest-region search, then align each vote to its receiver's actual grid."""
        if vote.size(1) != len(SITES):
            raise ValueError('Expected one local response per active LCA')
        coeff = self.coefficients_by_site()
        maps = {}
        for stride in (2, 4, 8):
            indices = [i for i, name in enumerate(SITES) if DOWNSAMPLE[int(name[-1])] == stride]
            size = (rgb.size(2) // stride, rgb.size(3) // stride)
            aligned = memory.aligned_vote(vote[:, indices], boxes, size)
            factor = 1. + aligned * coeff[None, indices, None, None]
            maps.update((SITES[i], m) for i, m in zip(indices, factor.split(1, 1)))
        if self.training:
            with torch.no_grad():
                increments = torch.stack([(maps[s] - 1.).abs().mean((1, 2, 3)).sum() for s in SITES])
                self.scale_totals = increments if self.scale_totals is None else self.scale_totals + increments
        return maps

    def modulation_stats(self):
        stats = dict(lca_coefficients=dict(zip(SITES, self.coefficients_by_site().detach().tolist())))
        if self.scale_totals is not None:
            stats['lca_abs_shift'] = dict(zip(SITES, (self.scale_totals / len(self.bank.keys)).tolist()))
            self.scale_totals = None
        return stats

    def estimate(self, hvi, stem, beta, rgb, *, message_scale=None):
        if message_scale is None:
            # Warmup and global beta score probes follow Online Global exactly.
            return super().estimate(hvi, stem, beta, rgb)
        _, response_weight = self.guidance(hvi, rgb)

        def exchange(level, hv, light):
            # Only LCA2 uses Response's weighted channel attention. Preserve
            # normal attention elsewhere and scale each CAB before residual add.
            weight = response_weight if level == 2 else None
            hv_name = f'HV_LCA{level}'
            hv_out, _ = weighted_lca(getattr(self, hv_name), hv, light, weight, 'hv', message_scale[hv_name])
            if level == 5:
                return hv_out, light, None
            i_name = f'I_LCA{level}'
            light_out, msg = weighted_lca(getattr(self, i_name), light, hv, weight, 'i', message_scale[i_name])
            return hv_out, light_out, msg

        hv0 = self.HVE_block0(hvi)
        hv, light, _ = exchange(1, self.HVE_block1(hv0), self.IE_block1(stem))
        hv, light, half_skip = self.down_to_quarter(hv, light)
        # As in AFBackbone, the two LCA2 outputs feed the skips only.
        hv_skip, light_skip, _ = exchange(2, hv, light)
        hv, light, _ = exchange(3, self.HVE_block3(hv), self.IE_block3(light))
        hv, light, _ = exchange(4, hv, light)
        hv, light, _ = exchange(5, self.HVD_block3(hv, hv_skip), self.ID_block3(light, light_skip))
        hv, light = self.up_to_half(hv, light, half_skip)
        hv_next, light_next, message = exchange(6, hv, light)
        return self.refine_local(hvi, rgb, (hv0, stem), (hv, light), (hv_next, light_next), message)

    @torch.inference_mode()
    def measure_sites(self, small, target, beta, alpha):
        """Per-anchor PSNR gain in each region for independent whole-message interventions."""
        hvi = self.encode_color(small, beta)
        stem = self.encode_intensity_input(small, hvi[:, 2:])
        errors = []
        for scales in interventions(small).split(self.probe_batch):
            n = len(scales)
            factors = {name: scales[:, i:i+1, None, None] for i, name in enumerate(SITES)}
            est = self.estimate(hvi.expand(n, -1, -1, -1), stem.expand(n, -1, -1, -1),
                                beta, small.expand(n, -1, -1, -1), message_scale=factors)
            pred = (alpha * self.decode_color(est.state, beta)).clamp(0., 1.)
            errors.append(patches((pred - target).square().mean(1, keepdim=True)).squeeze(-1))
        weak, strong = torch.cat(errors).reshape(len(SITES), 2, -1).unbind(1)
        return (10 * ((weak + 1.e-10) / (strong + 1.e-10)).log10()).T


def options(parser):
    online.options(parser, all_lca=True)
    parser.add_argument('--lca-probe-batch', type=int, default=4,
                        help='Number of independent thumbnail interventions per forward during refresh')


def configure(model, config):
    memory.configure(model, config)
    if config['lca_probe_batch'] < 1 or model.memory_mode != 'all-lca':
        raise ValueError('Expected all-lca with --lca-probe-batch >= 1')
    model.probe_batch = config['lca_probe_batch']


if __name__ == '__main__':
    runner.main(VARIANT, AllLCACIDNet, memory.backward, options, configure=configure,
                resume_keys=online.RESUME_KEYS, train_dataset=memory.MemoryCrops, setup_run=online.setup_run,
                before_epoch=online.before_epoch, after_epoch=online.after_epoch)
