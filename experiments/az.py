"""AZ: learn a blockwise step size for AF-wide's final HVI correction."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.af_backbone import AFBackbone, conv, resize, run

# Put the original step first so tied logits / tied supervision prefer AF-wide.
STEPS = (1., 0., 0.5, 1.5)


def block_mean(x, size):
    return F.avg_pool2d(x, size, size, ceil_mode=True, count_include_pad=False)


def expand_blocks(x, size, shape):
    return x.repeat_interleave(size, -2).repeat_interleave(size, -1)[..., :shape[0], :shape[1]]


class StepCIDNet(AFBackbone):
    def __init__(self):
        super().__init__()
        self.selector = nn.Sequential(conv(9, 48, 3), nn.SiLU(), conv(48, 48, 3),
                                      nn.SiLU(), conv(48, len(STEPS)))
        nn.init.zeros_(self.selector[-1].weight)
        self.block = 16

    def components(self, hvi, stem):
        hvi, *features = self.encode_stages(hvi, stem)
        guide = hvi if self.use_input else torch.zeros_like(hvi)
        updated = self.coarse_residual(hvi, self.proposal(*features))
        delta = self.fine(torch.cat((guide, updated), 1))
        return hvi, updated, delta

    def select(self, hvi, updated, delta):
        state = hvi + updated
        cues = F.avg_pool2d(torch.cat((hvi, state, delta), 1), 2)
        scores = block_mean(resize(self.selector(cues), state.shape[-2:]), self.block)
        prob = scores.softmax(1)
        hard = F.one_hot(scores.argmax(1), len(STEPS)).permute(0, 3, 1, 2).to(scores)
        weights = hard + (prob - prob.detach()) if self.training else hard
        step = (weights * scores.new_tensor(STEPS)[None, :, None, None]).sum(1, keepdim=True)
        scaled = delta * expand_blocks(step, self.block, delta.shape[-2:])
        return self.trans.PHVIT(hvi + (updated + scaled)), scores

    def enhance(self, hvi, stem):
        output, _ = self.select(*self.components(hvi, stem))
        return output

    @torch.no_grad()
    def candidate_errors(self, hvi, updated, delta, target, protocol):
        """Squared RGB errors in the runner's 8-bit units, excluding eval padding."""
        height, width = target.shape[-2:]
        gt = (target * 255).round()
        errors = []
        for step in STEPS:
            rgb = self.trans.PHVIT(hvi + (updated + step * delta), gated=protocol == 'lolv1', gated2=False)
            if protocol == 'lolv2-real':
                rgb = rgb * 0.8
            pred = (rgb[..., :height, :width].clamp(0, 1) * 255).byte().float()
            errors.append((pred - gt).square().mean(1, keepdim=True))
        return torch.cat(errors, 1)


def backward(model, low, target, objective, args):
    parts = model.components(*model.input_features(low))
    output, scores = model.select(*parts)
    loss = sum(objective(model, output, target))
    if args.step_weight:
        errors = model.candidate_errors(*parts, target, args.eval_protocol)
        labels = block_mean(errors, model.block).argmin(1)
        loss = loss + args.step_weight * F.cross_entropy(scores, labels)
    loss.backward()
    return loss.detach()


def options(parser):
    parser.add_argument('--block', type=int, default=16)
    parser.add_argument('--step-weight', type=float, default=0.1)
    parser.add_argument('--residual-only', action='store_true', help='Zero the AF correction heads’ input guide')
    parser.add_argument('--freeze-epochs', type=int, default=0)


def configure(model, config):
    if config['block'] < 1 or not 0 <= config['freeze_epochs'] <= config['epochs']:
        raise ValueError('Require block >= 1 and 0 <= freeze-epochs <= epochs')
    if not math.isfinite(config['step_weight']) or config['step_weight'] < 0:
        raise ValueError('step-weight must be finite and nonnegative')
    model.block = config['block']
    model.use_input = not config.get('residual_only', False)


def prepare_train(model, args):
    if args.freeze_epochs and not args.source_checkpoint:
        raise ValueError('--freeze-epochs requires trained --init-af-wide weights on a fresh run')


def before_epoch(model, args, epoch):
    model.requires_grad_(epoch > args.freeze_epochs)
    model.selector.requires_grad_(True)


if __name__ == '__main__':
    run('az', StepCIDNet, options, configure, ('block', 'step_weight', 'freeze_epochs', 'residual_only'),
        backward=backward, prepare_train=prepare_train, before_epoch=before_epoch)
