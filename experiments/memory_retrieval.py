"""Input-only lookups in a frozen BG Local Response experience bank."""
import math
from typing import NamedTuple

import torch
from torch.nn import functional as F

from experiments.bg_brightness import channel_moment
from experiments.response_attention import response_statistics, response_weight


THUMB = (160, 240)
GRID = (10, 15)
BETAS = (0., .5, 1.)


class GlobalQuery(NamedTuple):
    index: torch.Tensor
    valid: torch.Tensor
    beta: torch.Tensor
    confidence: torch.Tensor


def patches(t):
    """Row-major overlapping windows with half-window stride and valid borders."""
    cells = F.adaptive_avg_pool2d(t, (2 * GRID[0], 2 * GRID[1]))
    return F.avg_pool2d(cells, 4, stride=2, padding=1, count_include_pad=False).flatten(2).transpose(1, 2)


def _moments(t):
    mean = patches(t)
    std = (patches(t.square()) - mean.square()).clamp_min(0.).sqrt()
    return torch.cat((mean, std), dim=-1)


@torch.no_grad()
def descriptor(x):
    """52 pooled statistics from a low RGB thumbnail at the MaxRGB anchor."""
    x = x.float()
    peak = x.amax(1, keepdim=True)
    light = peak.clamp_min(1.e-6).log()
    response = channel_moment(x, peak, 2.).log() / 2.
    stats = response_statistics(F.avg_pool2d(light, 4), F.avg_pool2d(response, 4))
    rgb = torch.cat((torch.log1p(255 * x), torch.log1p(255 * peak),
                     x / (x.sum(1, keepdim=True) + 3 / 255)), dim=1)
    fields = torch.cat((_moments(rgb), _moments(torch.cat((response, light), dim=1)),
                        _moments(torch.cat((*stats, response_weight(stats)), dim=1))), dim=-1)
    return torch.cat((fields.mean(1), fields.std(1, unbiased=False)), dim=1)


@torch.no_grad()
def local_keys(hv, light):
    """Per-region features from the two streams immediately before LCA2."""
    return torch.cat([patches(F.normalize(t.float(), dim=1)) for t in (hv, light)], dim=-1)


def _tv(p, q):
    return .5 * (p - q).abs().sum(dim=-1)


@torch.no_grad()
def global_query(keys, alt_keys, bank_keys, scores, exclude, k, temperature):
    """Vote over three measured full-frame PSNRs. A masked slot is never a vote."""
    if k < 1 or not len(bank_keys) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Expected a nonempty bank, positive k and finite positive temperature')
    k = min(k, len(bank_keys))
    if exclude is None:
        exclude = keys.new_zeros((len(keys), len(bank_keys)), dtype=torch.bool)

    # Each query may exclude a different capture group. Excluded data must not
    # contribute even to descriptor standardization.
    ref = bank_keys.float().unsqueeze(0)
    mask = exclude.unsqueeze(-1)
    count = (~mask).sum(1, keepdim=True).clamp_min(1)
    mean = ref.masked_fill(mask, 0.).sum(1, keepdim=True) / count
    centered = (ref - mean).masked_fill(mask, 0.)
    std = (centered.square().sum(1, keepdim=True) / count).sqrt().clamp_min(1.e-4)
    refs = (centered / std).clamp(-5., 5.)

    def lookup(q):
        query = ((q.float().unsqueeze(1) - mean) / std).clamp(-5., 5.)
        distance = (query - refs).square().mean(-1).masked_fill(exclude, torch.inf)
        d, idx = distance.topk(k, largest=False)
        valid = d.isfinite()
        n = valid.sum(1, keepdim=True).clamp_min(1)
        votes = scores[idx].float().masked_fill(~valid.unsqueeze(-1), 0.)
        votes = votes - votes[..., 1:2]
        gains = votes.sum(1) / n
        scatter = (votes - gains[:, None]).square().masked_fill(~valid.unsqueeze(-1), 0.)
        stderr = (scatter.sum(1) / (n * (n - 1)).clamp_min(1)).sqrt()
        prob = ((gains - stderr) / temperature).softmax(-1)
        return idx, valid, d, votes, prob

    index, valid, distance, votes, prob = lookup(keys)
    alt = lookup(alt_keys)[-1]
    n = valid.sum(1).clamp_min(1)
    proximity = (-.5 * distance.masked_fill(~valid, 0.).sum(1) / n).exp()
    top, second = prob.topk(2).values.unbind(1)
    disagreement = _tv((votes / temperature).softmax(-1), prob[:, None])
    agreement = 1 - (disagreement * valid).sum(1) / n
    confidence = (top - second) * proximity * agreement * (1 - _tv(prob, alt))
    beta = (prob * prob.new_tensor(BETAS)).sum(1)
    return GlobalQuery(index, valid, beta[:, None, None, None], confidence.clamp(0., 1.)[:, None, None, None])


@torch.no_grad()
def local_vote(query, beta, index, valid, bank_keys, gains):
    """Match regions independently at the two bracketing anchors, then interpolate gains."""
    query = F.normalize(query.float(), dim=-1)
    position = beta.float().reshape(-1, 1).clamp(0., 1.) * (len(BETAS) - 1)
    left = position.long().clamp_max(len(BETAS) - 2)
    # Reuse exactly the same nearest regions for every intervention in the bank.
    if gains.ndim == 3:
        gains = gains.unsqueeze(-1)
    fraction = (position - left)[:, :, None, None]
    total = query.new_zeros((*query.shape[:2], gains.size(-1)))
    magnitude = torch.zeros_like(total)

    def matched(ids, anchor):
        references = F.normalize(bank_keys[ids, anchor].float(), dim=-1)
        similarity = query[:, None] @ references.transpose(-1, -2)
        # A zero feature in a black region does not define a cosine direction.
        similarity.masked_fill_(~references.any(-1).unsqueeze(-2), -torch.inf)
        best, match = similarity.max(-1)
        take = match.unsqueeze(-1).expand(-1, -1, -1, gains.size(-1))
        return gains[ids, anchor].float().gather(2, take).masked_fill(~best.isfinite().unsqueeze(-1), 0.)

    # Bound the number of B x K pairs in the dense region-similarity tensor.
    step = max(1, 32 // len(query))
    for start in range(0, index.shape[1], step):
        ids = index[:, start:start + step]
        values = torch.lerp(matched(ids, left), matched(ids, left + 1), fraction)
        values = values.masked_fill(~valid[:, start:start + step, None, None], 0.)
        total += values.sum(1)
        magnitude += values.abs().sum(1)
    vote = total / (magnitude + .001 * valid.sum(1)[:, None, None]).clamp_min(1.e-8)
    vote = vote.masked_fill(~query.any(-1, keepdim=True), 0.)
    return vote.transpose(1, 2).reshape(len(query), gains.size(-1), *GRID)
