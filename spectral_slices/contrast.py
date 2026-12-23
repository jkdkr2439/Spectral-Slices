"""Controlled, whole-utterance EQ for a listening pair."""

import re
import subprocess
import numpy as np
from scipy.signal import resample_poly, welch
from scipy.optimize import brentq
from .core import RATE


def loudness(x, ffmpeg="ffmpeg"):
    p = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-nostats",
            "-f",
            "f32le",
            "-ar",
            str(RATE),
            "-ac",
            str(x.shape[1]),
            "-i",
            "pipe:0",
            "-af",
            "loudnorm=I=-18:TP=-1:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ],
        input=x.astype("<f4").tobytes(),
        stderr=subprocess.PIPE,
        check=True,
    )
    m = re.search(rb'"input_i"\s*:\s*"([^"]+)"', p.stderr)
    if not m or not np.isfinite(float(m[1])):
        raise ValueError("Integrated loudness unavailable. Use longer, audible speech.")
    return float(m[1])


def ratio(x, low=1500, high=4500):
    """Ratio of two integrated Welch PSDs. All bins have equal width."""
    if len(x) < 2880:
        raise ValueError("Need 60 ms or more")
    f, w = welch(x.mean(1), RATE, window="hann", nperseg=2880, noverlap=2640, nfft=4800)
    bass = w[(f >= 80) & (f < 300)].sum()
    band = w[(f >= low) & (f < high)].sum()
    if min(bass, band) < 1e-10:
        raise ValueError("Insufficient energy for ratio")
    return float(band / bass)


def tilt(x, factor):
    if not 0.25 <= factor <= 4:
        raise ValueError("Factor must be in [0.25, 4]")
    if factor == 1:
        return x.copy()
    n = len(x) + RATE
    ft = np.fft.rfft(np.pad(x, ((RATE // 2, RATE // 2), (0, 0))), axis=0)
    f = np.fft.rfftfreq(n, 1 / RATE)
    curve = -0.5 * np.cos(
        np.pi * np.clip(np.log2(np.maximum(f, 1) / 300) / np.log2(5), 0, 1)
    )

    def apply(db):
        return np.fft.irfft(ft * 10 ** (curve[:, None] * db / 20), n, axis=0)[
            RATE // 2 : RATE // 2 + len(x)
        ]

    target = ratio(x) * factor
    db = brentq(lambda g: ratio(apply(g)) - target, -10, 10)
    return apply(db)


def pair(x, ffmpeg="ffmpeg", target=-17.4, low=30):
    if low not in (30, 70):
        raise ValueError("Choose 30 or 70 percent for the first sample")
    if len(x) < RATE * 0.4:
        raise ValueError("Need at least 400 ms for loudness matching")
    out = {}
    for k in (low, 130):
        y = tilt(x, k / 100)
        out[k] = y * 10 ** ((target - loudness(y, ffmpeg)) / 20)
    # Match the strong contrast to the measured level of the unchanged high take.
    if low == 30:
        anchor = loudness(out[130], ffmpeg)
        for _ in range(3):
            delta = anchor - loudness(out[low], ffmpeg)
            if abs(delta) < 0.01:
                break
            out[low] *= 10 ** (delta / 20)
    peak = max(abs(resample_poly(y, 4, 1, axis=0)).max() for y in out.values())
    return {k: y * min(1, 0.87 / peak) for k, y in out.items()}
