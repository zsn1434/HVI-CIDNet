"""Reproduce the frozen LOLv2-Real Response gain and placement diagnostics on CPU.

No fitting. Only the scoring step reads paired references. All gains are saved
before any GT-based control is calculated. See README-bg-scene.md for usage.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from experiments import bg_local as loc
from experiments import bg_local_response as res
from experiments.response_attention import response_statistics, response_weight
from experiments.scene_calibration import adjusted_state
from experiments.scene_rules import candidates, energy

W = np.array([0.299, 0.587, 0.114])
WEIGHTS = Path(__file__).resolve().parents[1] / 'weights/real_bg_local_response_2009891128/best.pt'


def read(file):
    return np.array(Image.open(file).convert('RGB'))


def write(file, rows):
    with open(file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def arr(x):
    return x[0].permute(1, 2, 0).contiguous().numpy()


def cl(x):
    return x.contiguous(memory_format=torch.channels_last)


def tensor(x):
    return cl(torch.from_numpy(x).float().permute(2, 0, 1)[None]) / 255.0


def load(ckpt, cls):
    expected = '2f09f8523b92d7027a3c5ff78e2ca8c99cc6d8f42938442ac3ebeadaf8b04a6e'
    if hashlib.sha256(ckpt.read_bytes()).hexdigest() != expected:
        raise ValueError('This experiment pins the Real Response checkpoint (seed 2009891128)')
    ck = torch.load(ckpt, map_location='cpu', weights_only=True)
    model = cls().eval()
    model.load_state_dict(ck['model'], strict=True)
    res.configure(model, ck['config'])
    model.trans.gated = False
    model.trans.gated2 = True
    model.trans.alpha = 0.8
    return model.to(memory_format=torch.channels_last)


class Capture(res.ResponseLocalCIDNet):
    def output_delta(self, hv, light):
        self.last_proposal = super().output_delta(hv, light)
        return self.last_proposal


def decode(m, z, b):
    return m.decode_color(z, b) * 255


class ReweightedResponse(res.ResponseLocalCIDNet):
    def moment(self, x, peak):
        z = x / torch.where(peak > 0, peak, 1.0)
        t = z.square()
        q = self.w[:, 0:1] * t[:, :1] + self.w[:, 1:2] * t[:, 1:2] + self.w[:, 2:3] * t[:, 2:3]
        return torch.where(peak > 0, q, 1.0)

    def encode_light(self, rgb, peak, beta):
        return peak * (self.moment(rgb, peak).log() * (beta / 2)).exp()

    def logdiff(self, rgb):
        return self.moment(rgb, rgb.amax(1, keepdim=True)).log() / 2

    def guidance(self, hvi, rgb):
        stats = response_statistics(
            F.avg_pool2d(hvi[:, 2:].clamp_min(loc.FLOOR).log(), 4), F.avg_pool2d(self.logdiff(rgb), 4)
        )
        return stats, response_weight(stats, self.response_mode)

    def local_basis(self, rgb, intensity):
        return loc.centered_basis(intensity, self.logdiff(rgb), orthogonal=self.orthogonal)


def run(m, x):
    h, s, b, _ = m.input_features(x)
    saved = []

    def pre(mod, features):
        saved.append(features[0])

    handle = m.fine.register_forward_pre_hook(pre)
    try:
        e = m.estimate(h, s, b, x)
    finally:
        handle.remove()
    c = h + saved[0][:, 3:]
    return decode(m, c, b), decode(m, e.state, b)


def primary(m, x):
    h, stem, b, _ = m.input_features(x)
    est = m.estimate(h, stem, b, x)
    r = m.last_proposal
    L, C = m.local_basis(x, h[:, 2:])
    scores = loc.expand_blocks(est.a) * L + loc.expand_blocks(est.b) * C
    d = h + r
    v, i = d.split((2, 1), 1)
    pooled = cl(F.avg_pool2d(torch.cat((h, r), 1), 2))
    ch, ci = m.coarse(pooled).split((2, 1), 1)
    D = ci + m.coarse_guide(pooled)
    p = i + (loc.expand_blocks(D) + loc.remove_block_mean(loc.resize(D, i.shape[-2:])))
    cv = v + loc.resize(ch, i.shape[-2:])
    c = cl(torch.cat((cv, p), 1))
    z = finish(m, h, c, scores)
    full = decode(m, z, b)

    if not torch.equal(full.byte(), decode(m, est.state, b).byte()):
        raise RuntimeError('Replay failed')
    return h, b, scores, d, c, full


def finish(m, h, c, scores):
    v = c[:, :2] + m.fine(cl(torch.cat((h, c - h), 1)))
    return torch.cat((v, loc.redistribute(c[:, 2:], scores)), 1)


def preview(m, x, d, c, b, full):
    coarse = decode(m, c, b)
    draft = decode(m, d, b)
    small = F.interpolate(x, size=(128, 192), mode='bilinear', align_corners=False, antialias=True)
    # 6 overlapping 240 x 240 windows from the original, 120 x 120 preview per view.
    windows = [(j, i) for j in (0, 160) for i in (0, 180, 360)]
    crops = cl(torch.cat([x[:, :, j : j + 240, i : i + 240] for j, i in windows]))
    views = F.avg_pool2d(crops, 2)
    c_view, y_view = run(m, views)
    c_small, y_small = run(m, cl(torch.cat([small, (small * 0.80), (small * 1.25).clamp(0, 1)])))

    def packed(a):
        return a.permute(0, 2, 3, 1).numpy()

    return dict(
        coarse=arr(coarse),
        draft=arr(draft),
        full=arr(full),
        windows=windows,
        cv=packed(c_view),
        yv=packed(y_view),
        cs=packed(c_small),
        ys=packed(y_small),
    )


def score(pred, target):
    y = np.clip(pred, 0, 204).astype(np.uint8).astype(np.float32)
    gt = target.astype(np.float32)
    mse = np.mean(np.square(y - gt), dtype='float64')

    def chroma(z):
        denom = z.sum(-1, keepdims=True)
        return np.where(denom > 0, z / denom.clip(1), 1.0 / 3.0)

    valid = gt.sum(-1) > 76.5
    color = float(100 * np.abs(chroma(y) - chroma(gt))[valid].mean()) if valid.any() else None
    yerr = cv2.absdiff(cv2.cvtColor(y, cv2.COLOR_RGB2GRAY), cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY)).mean()
    return dict(psnr=10 * np.log10(255.0**2 / (mse + 1e-8)), color=color, Y_mae=yerr)


def row(k, tag, v):
    return dict(image=k, method=tag, r=v[0], g=v[1], b=v[2])


def mean_ci(d, labels):
    groups = np.array([d[labels == x].mean() for x in np.unique(labels)])
    lo, hi = np.quantile(np.random.default_rng(315).choice(groups, (5000, len(groups))).mean(1), [0.025, 0.975])
    return groups.mean(), lo, hi


def gain_errors(predicted, controls):
    """Evaluate saved estimates without feeding reference gains back into inference."""
    output = []
    for target in ('oracle_coarse', 'oracle_full'):
        truth = {r['image']: [r[c] for c in 'rgb'] for r in controls if r['method'] == target}
        for method in dict.fromkeys(r['method'] for r in predicted):
            rows = [r for r in predicted if r['method'] == method]
            a = np.log([[r[c] for c in 'rgb'] for r in rows])
            b = np.log([truth[r['image']] for r in rows])
            err = a - b
            common = err.mean(1, keepdims=True)
            active = abs(b) > np.log(1.05)
            ok = (a * b > 0).astype(float) + 0.5 * (abs(a) < 1e-10)
            output.append(
                dict(
                    target=target,
                    method=method,
                    relpct=100 * abs(np.expm1(err)).mean(),
                    logMAE=abs(err).mean(),
                    commonMAE=abs(common).mean(),
                    colorMAE=abs(err - common).mean(),
                    agree=ok[active].mean() if active.any() else None,
                    n=active.sum(),
                )
            )
    return output


def brightness_ratio(coarse, gains):
    """RGB control matching the per-pixel I2 change, before any output clipping."""
    power = np.square(coarse) * W.astype('float32')
    total = power.sum(-1, keepdims=True)
    updated = (power * (gains**2)).sum(-1, keepdims=True)
    return np.sqrt(np.divide(updated, total, out=np.ones_like(total), where=total > 0))


def summarize(records):
    values = {(r['image'], r['method'], r['path']): r for r in records}
    rows = []
    for tag, mode in dict.fromkeys((r['method'], r['path']) for r in records):
        select = [r for r in records if r['method'] == tag and r['path'] == mode]
        s = np.array([x['psnr'] for x in select])
        labels = np.array([x['group'] for x in select])
        alt = 'coarse_rgb' if mode == 'coarse_rgb' else 'rgb'
        d = s - np.array([values[x['image'], 'identity', alt]['psnr'] for x in select])
        delta = s - np.array([values[x['image'], tag, 'rgb']['psnr'] for x in select])
        m, lo, hi = mean_ci(delta, labels)
        md, low, high = mean_ci(d, labels)
        rows.append(
            dict(
                method=tag,
                path=mode,
                n=len(s),
                psnr=s.mean(),
                delta=d.mean(),
                groupDelta=md,
                lo=low,
                hi=high,
                wins=sum(d > 0),
                color=np.mean([r['color'] for r in select if r['color'] is not None]),
                vsRGB=delta.mean(),
                winsVsRGB=sum(delta > 0),
                groupVsRGB=m,
                loVsRGB=lo,
                hiVsRGB=hi,
            )
        )
    return rows


@torch.inference_mode()
def observe(args):
    root = args.data
    low = root / 'Low' if (root / 'Low').exists() else root
    normal = root / 'Normal' if (root / 'Normal').exists() else root
    files = sorted(low.glob('low*.png'))
    if not files:
        raise ValueError('No low*.png images found')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('Use a fresh output directory')
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    model = load(WEIGHTS, Capture)
    estimates = {}
    votes = []
    rows = []
    cache = out / 'states'
    cache.mkdir()
    for file in files:
        k = file.stem
        raw = read(file)
        if raw.shape != (400, 600, 3):
            raise ValueError('The six view coordinates require 600x400 Real images')
        x = tensor(raw)
        h, b, scores, d, c, full = primary(model, x)
        features = preview(model, x, d, c, b, full)
        g, spread, views = candidates(raw, features)
        votes.extend(dict(image=k, window=i, r=v[0], g=v[1], b=v[2]) for i, v in enumerate(views))
        estimates[k] = g
        rows.extend(dict(**row(k, tag, v), crop_dispersion=spread) for tag, v in g.items())
        torch.save((h, b, scores, c, full), cache / (k + '.pt'))
        print('Predicted', k, flush=True)
    write(out / 'predicted.csv', rows)
    write(out / 'votes.csv', votes)
    if args.predict_only:
        return
    reweighted = load(WEIGHTS, ReweightedResponse) if not args.skip_coordinates else None
    groups = {}
    truth = []
    records = []
    sample_ids = set(args.examples)
    for file in files:
        k = file.stem
        target = read(normal / ('normal' + k[3:] + '.png'))
        if target.shape != (400, 600, 3):
            raise ValueError('Expected 600x400 GT')
        mark = hashlib.sha256(target.tobytes()).hexdigest()
        first = mark not in groups
        group = groups.setdefault(mark, len(groups))
        h, b, scores, c, full = torch.load(cache / (k + '.pt'), map_location='cpu', weights_only=True)
        raw = model.decode_color(c, b, apply_gates=False)
        coarse = arr(decode(model, c, b))
        estimated = estimates[k]
        # GT references are never candidates for inference.
        controls = {
            'oracle_coarse': energy(target) / energy(coarse),
            'oracle_full': energy(target) / energy(arr(full)),
        }
        truth.extend(row(k, tag, v) for tag, v in controls.items())

        def add(tag, mode, pixels):
            records.append(dict(image=k, group=group, method=tag, path=mode, **score(pixels, target)))
            if k in sample_ids and tag in ('identity', 'crop', 'neutral', 'oracle_coarse', 'oracle_full'):
                Image.fromarray(np.clip(pixels, 0, 204).astype('uint8')).save(out / f'{k}_{tag}_{mode}.png')

        for tag, v in {**estimated, **controls}.items():
            vector = v.astype('float32')
            add(tag, 'rgb', arr(full) * vector)
            if tag in controls:
                common = np.exp(np.mean(np.log(vector)))
                add(tag, 'common_rgb', arr(full) * common)
                add(tag, 'color_rgb', arr(full) * (vector / common))
            if tag in ('crop', 'small', 'neutral'):
                add(tag, 'rgb_sqrt', arr(full) * np.sqrt(vector))
                add(tag, 'rgb_i', arr(full) * brightness_ratio(coarse, vector))
            if tag not in ('identity', 'crop', 'neutral', 'small', 'oracle_coarse', 'oracle_full'):
                continue
            add(tag, 'coarse_rgb', coarse * v.astype('float32'))
            gain = raw.new_tensor(v)[None, :, None, None]
            for mode in ('i', 'hv', 'hvi'):
                if tag == 'identity' and mode != 'hvi':
                    continue
                changed = adjusted_state(model, c, raw, gain, mode, b)
                result = decode(model, finish(model, h, cl(changed), scores), b)
                if tag == 'identity' and not torch.equal(result.byte(), full.byte()):
                    raise RuntimeError('Gain identity failed')
                add(tag, mode, arr(result))
            if reweighted is not None and first and tag in ('crop', 'neutral', 'oracle_coarse', 'identity'):
                weight = W * v * v
                reweighted.w = gain.new_tensor(weight / weight.sum())[None, :, None, None]
                rerun = arr(reweighted(tensor(read(file))) * 255.0)
                if tag == 'identity' and np.max(abs(rerun - arr(full))) > 0.001:
                    raise RuntimeError('Coordinate identity failed')
                add(tag, 'coordinate_only', rerun)
                add(tag, 'coordinate_rgb', rerun * v.astype('float32'))
        print('Scored', k, flush=True)
    write(out / 'targets.csv', truth)
    write(out / 'gain_errors.csv', gain_errors(rows, truth))
    write(out / 'scores.csv', records)
    write(out / 'summary.csv', summarize(records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--skip-coordinates', action='store_true')
    parser.add_argument(
        '--predict-only', action='store_true', help='Generate the estimates without opening any target.'
    )
    parser.add_argument('--examples', nargs='*', default=['low00775', 'low00778', 'low00753', 'low00739'])
    observe(parser.parse_args())
