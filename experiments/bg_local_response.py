"""BG Local with coordinate-response-weighted channel attention at encoder level 2."""
from functools import partial

from torch.nn import functional as F

from experiments import ay, bg_brightness, bg_local
from experiments.bg_local import backward
from experiments.response_attention import (
    response_cab,
    response_statistics,
    response_weight,
)
from experiments.runner import main

VARIANT = 'bg_local_response'
RESUME_KEYS = (*bg_local.RESUME_KEYS, 'response_mode', 'response_branch')


def coordinate_response(hvi, rgb, order, mode='joint'):
    rgb = bg_local.stable_dtype(rgb)
    r = bg_brightness.channel_moment(rgb, rgb.amax(1, keepdim=True), order).log() / order
    log_i = bg_local.stable_dtype(hvi[:, 2:]).clamp_min(bg_local.FLOOR).log()
    stats = response_statistics(F.avg_pool2d(log_i, 4), F.avg_pool2d(r, 4))
    return stats, response_weight(stats, mode)


def weighted_lca(block, x, y, weight, branch, message_scale=None):
    """Preserve the two CIDNet residual conventions and expose the CAB message."""
    nx, ny = block.norm(x), block.norm(y)
    message = block.ffn(nx, ny) if weight is None else response_cab(block.ffn, nx, ny, weight)
    if message_scale is not None:
        message = message * message_scale
    x = x + message
    detail = block.gdfn(block.norm(x))
    return (x + detail if branch == 'i' else detail), message


class ResponseLocalCIDNet(bg_local.LocalCIDNet):
    def __init__(self):
        super().__init__()
        self.response_mode = 'joint'
        self.response_branch = 'both'

    def guidance(self, hvi, rgb):
        return coordinate_response(hvi, rgb, self.intensity_order, self.response_mode)

    def exchange_response(self, hv, light, hvi, *, weight, message_scale=None):
        # Keep CIDNet's two distinct residual conventions and the original bottleneck inputs.
        def update(block, x, y, branch):
            if self.response_branch not in ('both', branch):
                return block(x, y)
            scale = message_scale if branch == 'i' else None
            return weighted_lca(block, x, y, weight, branch, scale)[0]

        return hv, light, update(self.HV_LCA2, hv, light, 'hv'), update(self.I_LCA2, light, hv, 'i')

    def estimate(self, hvi, stem, beta, rgb, *, message_scale=None):
        if message_scale is not None and (self.response_mode == 'off' or self.response_branch == 'hv'):
            raise ValueError('Scaling requires an active I_LCA2 response')
        exchange = None
        if self.response_mode != 'off':
            _, weight = self.guidance(hvi, rgb)
            exchange = partial(self.exchange_response, weight=weight, message_scale=message_scale)
        return super().estimate(hvi, stem, beta, rgb, quarter_exchange=exchange)


def options(parser):
    bg_local.local_options(parser)
    parser.add_argument('--response-mode', choices=('joint', 'product', 'contrast', 'shuffle', 'off'),
                        default='joint')
    parser.add_argument('--response-branch', choices=('both', 'i', 'hv'), default='both',
                        help='Receiver of the modified attention message')


def configure(model, config):
    bg_local.configure(model, config)
    model.response_mode = config['response_mode']
    model.response_branch = config['response_branch']


if __name__ == '__main__':
    main(VARIANT, ResponseLocalCIDNet, backward, options, configure=configure,
         resume_keys=RESUME_KEYS, train_dataset=ay.ContextCrops,
         evaluation_predictor=bg_brightness.evaluation_predictor,
         init_variant=(bg_local.VARIANT, bg_local.LocalCIDNet))
