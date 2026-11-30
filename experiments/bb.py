"""BB: retrieve chroma from reliable matching patches inside the same low-light image."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.af_backbone import AFBackbone, conv, run


def gather_sites(features, indices):
    values = features.flatten(2).transpose(1, 2)
    return values.gather(1, indices[..., None].expand(-1, -1, values.size(-1)))


def shuffled_donors(values, light, valid):
    """Rotate values among valid donors in the same 0.05-wide input brightness bin."""
    result = values.clone()
    for batch in range(values.size(0)):
        bins = (light[batch] * 20).long()
        for group in bins[valid[batch]].unique():
            ids = (valid[batch] & (bins == group)).nonzero(as_tuple=True)[0]
            result[batch, ids] = values[batch, ids.roll(1)]
    return result


class ReferenceColorCIDNet(AFBackbone):
    def __init__(self):
        super().__init__()
        self.query = conv(72, 32)
        self.key = conv(72, 32)
        self.key.load_state_dict(self.query.state_dict())
        self.value = conv(72, 48)
        self.fuse = nn.Sequential(conv(123, 64, 3), nn.SiLU(), conv(64, 72))
        self.gate = conv(3, 1)
        nn.init.zeros_(self.fuse[-1].weight)
        self.match_mode = 'matched'

    def retrieve(self, hv, light, hvi):
        batch, _, height, width = hv.shape
        intensity = hvi[:, 2:]
        mean = F.avg_pool2d(intensity, 4)
        peak = F.max_pool2d(intensity, 4)
        brightness = mean.flatten(1)
        dark = brightness <= brightness.median(1, keepdim=True).values
        threshold = torch.quantile(brightness.detach(), 0.65, dim=1).view(batch, 1, 1, 1)
        reliable = (mean > threshold) & (mean > 4 / 255) & (peak < 0.98)
        strength, sites = F.adaptive_max_pool2d(mean.masked_fill(~reliable, -1),
                                                (min(8, height), min(8, width)), return_indices=True)
        sites = sites.flatten(1)
        duplicates = (sites[:, :, None] == sites[:, None, :]).tril(diagonal=-1).any(-1)
        valid = (strength.flatten(1) >= 0) & ~duplicates

        descriptor = F.normalize(hv, dim=1) + F.normalize(light, dim=1)
        queries = F.normalize(self.query(descriptor).flatten(2).transpose(1, 2), dim=-1)
        keys = F.normalize(gather_sites(self.key(descriptor), sites), dim=-1)
        values = gather_sites(self.value(hv), sites)
        if self.match_mode == 'shuffled':
            values = shuffled_donors(values, brightness.gather(1, sites), valid)
        similarity = queries @ keys.transpose(1, 2)
        # Approximate mutual matching: donor must rate this dark query close to its best.
        reverse_best = similarity.masked_fill(~dark[:, :, None], -2).amax(1, keepdim=True)
        eligible = (dark[:, :, None] & valid[:, None, :] & (similarity >= 0.2)
                    & (similarity >= reverse_best - 0.08))
        scores, matches = similarity.masked_fill(~eligible, -2).topk(min(4, sites.size(1)), dim=-1)
        accepted = scores >= 0.2
        weights = (scores * 10).softmax(-1) * accepted
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        donors = values[torch.arange(batch, device=hv.device)[:, None, None], matches]
        retrieved = (donors * weights[..., None]).sum(2).transpose(1, 2).reshape(batch, 48, height, width)
        best = scores[..., 0].clamp_min(0)
        second = scores[..., 1].clamp_min(0) if scores.size(-1) > 1 else torch.zeros_like(best)
        confidence = torch.stack((best, best - second, brightness), 1).reshape(batch, 3, height, width)
        active = accepted.any(-1).reshape(batch, 1, height, width)
        residual = self.fuse(torch.cat((hv, retrieved, confidence), 1))
        return hv + active * self.gate(confidence).sigmoid() * residual

    def quarter_decoder(self, hv, light, hvi):
        hv, light = super().quarter_decoder(hv, light, hvi)
        if self.match_mode != 'off':
            hv = self.retrieve(hv, light, hvi)
        return hv, light


def options(parser):
    parser.add_argument('--match-mode', choices=('matched', 'shuffled', 'off'), default='matched')


def configure(model, config):
    model.match_mode = config['match_mode']


if __name__ == '__main__':
    run('bb', ReferenceColorCIDNet, options, configure, ('match_mode',))
