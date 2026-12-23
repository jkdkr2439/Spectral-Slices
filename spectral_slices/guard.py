"""Limit concurrent mid and presence losses measured against an aligned input."""

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal.windows import hann
from .core import render, RATE, edges


def relative(x):
    mono = x.mean(axis=1)
    n = (len(x) + 239) // 240
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(mono, (1800, 2040)), 3840)[
        ::240
    ][:n]
    f = np.fft.rfftfreq(3840, 1 / RATE)
    w = hann(3840, sym=False)
    e = np.empty((3, n))
    for i in range(0, n, 512):
        a = frames[i : i + 512]
        p = abs(np.fft.rfft((a - a.mean(1, keepdims=True)) * w)) ** 2
        for k, (lo, hi) in enumerate([(80, 300), (600, 1500), (1500, 4500)]):
            e[k, i : i + len(a)] = p[:, (f >= lo) & (f < hi)].sum(1)
    e = smooth(e, 9, axis=1)
    return 10 * np.log10((e[1:] + 1e-10) / (e[:1] + 1e-10))


def guard(dry, wet, start=0):
    if dry.shape != wet.shape or not (0 <= start < len(wet) / RATE):
        raise ValueError("Use aligned signals and a start time inside the recording")
    losses = relative(dry) - relative(wet)
    key = np.clip((losses.min(axis=0) - 0.3) / 0.85, 0, 1)
    key[(np.arange(len(key)) + 0.5) / 200 < start] = 0
    levels = smooth(
        key[None, :] * np.clip(losses - np.array([[1.15], [0.35]]), 0, 3.6),
        8,
        axis=1,
        truncate=3,
    )
    centers = np.sqrt(edges[:-1] * edges[1:])
    shapes = [
        np.interp(centers, q, [0, 1, 1, 0])
        for q in [(360, 590, 1300, 1750), (1300, 1750, 4400, 5600)]
    ]
    delta = levels.T @ np.stack(shapes)
    y = render(wet, np.c_[delta, np.zeros(len(delta))].astype("f"))

    def env(x):
        return smooth(
            np.add.reduceat(x.mean(1) ** 2, np.arange(0, len(x), 240)), 12, truncate=3
        )

    scale = np.sqrt((env(wet) + 1e-8) / (env(y) + 1e-8))
    return y * np.interp(np.arange(len(y)), np.arange(len(scale)) * 240 + 119.5, scale)[
        :, None
    ], levels
