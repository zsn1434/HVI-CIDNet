"""Inference-only rules. No target images or calibration files are read here."""

import numpy as np


def energy(x):
    return np.sqrt(np.mean(x.astype('float64') ** 2, axis=(0, 1))).clip(1.0e-6)


def restrict(g):
    return np.clip(g, 2.0 / 3.0, 1.5)


def norm(g):
    return g / np.exp(np.log(g).mean())


def average(x, s=8):
    h, w = x.shape[:2]
    return x.reshape(h // s, s, w // s, s, 3).mean((1, 3))


def rms_gray(z):
    return norm(1.0 / energy(z))


def edges(x):
    return norm(
        1.0
        / np.sqrt(np.mean(np.diff(x, axis=1) ** 2, (0, 1)) + np.mean(np.diff(x, axis=0) ** 2, (0, 1)) + 1e-4)
    )


def weighted_median(arr, wt):
    idx = np.argsort(arr, axis=0)
    cols = []
    for j in range(3):
        order = idx[:, j]
        prob = np.cumsum(wt[order])
        cols.append(arr[order[np.searchsorted(prob, prob[-1] * 0.5)], j])
    return np.array(cols)


def candidates(x, z):
    x = x.astype('float32')
    p = z['coarse']
    d = z['draft']
    E = energy(p)
    # near-neutral anchor from low only. Estimate chromatic ratios on corresponding coarse patches.
    a, b = average(x), average(p)
    keep = (a.min(2) >= 4) & (a.max(2) < 240) & (b.min(2) >= 8) & (b.max(2) < 202)
    spread = (a.max(2) - a.min(2)) / np.maximum(a.max(2), 1.0)
    ids = np.flatnonzero(keep)
    if len(ids) >= 10:
        ids = ids[np.argsort(spread.ravel()[ids])[: max(10, len(ids) // 5)]]
        neutral = norm(1 / np.median(b.reshape(-1, 3)[ids], axis=0))
    else:
        neutral = np.ones(3)
    meanY = p @ np.array([0.299, 0.587, 0.114], np.float32)
    mid = np.ones(3) * (255 * 0.45 / np.maximum(meanY.mean(), 1.0))
    white = np.ones(3) * (204 * 0.90 / max(np.percentile(meanY, 95), 1.0))
    G = dict(
        identity=np.ones(3),
        grayP=rms_gray(p),
        grayX=rms_gray(x),
        grayEdge=edges(b),
        neutral=neutral,
        mid=mid,
        white=white,
        midGray=mid * rms_gray(p),
        whiteNeutral=white * neutral,
        grayDraft=rms_gray(d),
    )
    # Crop ratio -- same stage compared at both sizes. Votes derived from the 6 windows only.
    windows = z['windows']
    known = np.stack([energy(p[j : j + 240, i : i + 240]) for j, i in windows])
    votes = np.array([energy(y) for y in z['cv']]) / known
    yvotes = np.array([energy(y) for y in z['yv']]) / known
    logs = np.log(votes)
    med = np.median(logs, 0)
    quality = np.array([np.mean(keep[j // 8 : j // 8 + 30, i // 8 : i // 8 + 30]) for j, i in windows])
    w = (0.05 + quality) / (1.0 + np.abs(logs - med).mean(1) / 0.05)
    crop = np.exp(med)
    small = np.stack([energy(y) for y in z['cs']]) / E
    G.update(
        crop=crop,
        cropPrior=np.exp(weighted_median(logs, w)),
        cropFinal=np.exp(np.median(np.log(yvotes), axis=0)),
        cropColor=norm(crop),
        cropLight=np.ones(3) * np.exp(med.mean()),
        cropHalf=np.sqrt(crop),
        small=small[0],
        symmetric=np.sqrt(small[1] * small[2]),
        smallColor=norm(small[0]),
        smallLight=np.ones(3) * np.exp(np.log(small[0]).mean()),
        smallFinal=energy(z['ys'][0]) / E,
    )
    return {k: restrict(v) for k, v in G.items()}, np.mean(abs(logs - med)), votes
