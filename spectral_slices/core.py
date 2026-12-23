"""Offline spectral slices. Time on axis 0, frequency on axis 1."""

import numpy as np
from scipy.fft import rfft, irfft
from scipy.signal.windows import hann
from scipy.ndimage import gaussian_filter1d

RATE = 48000
B = 85
edges = np.r_[np.arange(50, 500, 25), np.geomspace(500, 16000, 68)]


def measure(audio):
    """Measure band power and 40 ms broadband power, in dB, every 120 samples."""
    hop = 120
    audio = np.asarray(audio, dtype="f")
    if audio.ndim != 1 or len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError("Expected finite mono audio")
    F = (len(audio) + hop - 1) // hop
    out = np.zeros((F, B + 1), np.float32)
    for lo, hi, ms in [(0, 18, 80), (18, 48, 40), (48, B, 20)]:
        win = ms * 48
        w = hann(win, sym=False).astype("f")
        frames = np.lib.stride_tricks.sliding_window_view(
            np.pad(audio, (win // 2 - hop // 2, win // 2 + hop)), win
        )[::hop][:F]
        ind = np.searchsorted(np.fft.rfftfreq(win, 1 / RATE), edges[lo : hi + 1])
        assert np.all(np.diff(ind) > 0)
        for i in range(0, F, 512):
            v = frames[i : i + 512] * w
            p = abs(rfft(v, workers=2)) ** 2 * (2 / (win * (w @ w)))
            out[i : i + len(v), lo:hi] = np.add.reduceat(
                p[:, : ind[-1]], ind[:-1], axis=1
            )
            if ms == 40:
                out[i : i + len(v), -1] = (v * v).sum(axis=1) / (w @ w)
    return 10 * np.log10(np.maximum(out, 1e-12))


def filt(x, s, axis=0):
    return gaussian_filter1d(x, s, axis=axis, mode="nearest", truncate=3)


def profile(a, at=0, skip=0):
    data = measure(a)
    vol = data[:, B]
    good = (vol >= -44) & (at + (np.arange(len(vol)) + 0.5) / 400 >= skip)
    # Normalized smoothing across the whole timeline, including slice boundaries.
    weight = good.astype("f")
    sm = filt((data[:, :B] - vol[:, None]) * weight[:, None], 18) / np.maximum(
        filt(weight, 18)[:, None], 1e-6
    )
    return sm, good, vol


def width(seconds):
    if seconds not in (0.5, 1, 2):
        raise ValueError("Choose 0.5, 1 or 2 seconds")
    return int(400 * seconds)


def halves(a):
    """Means over two halves split by rank, sharing an odd central value."""
    if len(a) == 0:
        raise ValueError("Empty reference")
    x = np.sort(a.astype("d"), axis=0)
    n = len(x)
    k = n // 2
    h = 0.5 * x[k] if n % 2 else 0
    return np.stack(
        [(x[:k].sum(0) + h) / (0.5 * n), (x[n - k :].sum(0) + h) / (0.5 * n)]
    )


def references(z, valid, seconds, *, pooled=False, minimum=12):
    """Group active offsets. Substitute the pooled bounds if support is low."""
    w = width(seconds)
    if valid.sum() < minimum or minimum < 1:
        raise ValueError("Too few active frames for a reference")
    counts = np.bincount(np.flatnonzero(valid) % w, minlength=w)
    fallback = (counts < minimum) | pooled
    ref = np.empty((2, w, B), "f")
    if fallback.any():
        ref[:, fallback] = halves(z[valid])[:, None]
    for j in np.flatnonzero(~fallback):
        ref[:, j] = halves(z[j::w][valid[j::w]])
    return ref, counts, fallback


def excursion(v, lo, hi, pad, mode):
    margin = pad * (hi - lo)
    lb = lo - margin
    ub = hi + margin
    outside = (v < lb) | (v > ub)
    target = np.clip(v, lb, ub) if mode == "edge" else (lo + hi) / 2
    return np.where(outside, target - v, 0), outside


def gain(z, valid, vol, ref, pad=0.1, mode="center"):
    W = ref.shape[1]
    if mode not in ("center", "edge") or pad < 0:
        raise ValueError("Invalid target or pad")
    # Limit the requested dB adjustment before smoothing. Controls may carry
    # into adjacent bins or times, so never equate a target with measured output.
    total = len(valid)
    g = np.empty((total, B), dtype="f")
    for a in range(0, total, 16000):
        b = min(a + 16000, total)
        i = np.arange(a, b) % W
        delta, _ = excursion(z[a:b], ref[0, i], ref[1, i], pad, mode)
        trust = np.clip((z[a:b] + vol[a:b, None] + 82) / 16, 0, 1) * np.clip(
            (z[a:b] + 60) / 14, 0, 1
        )
        g[a:b] = np.clip(delta, -4.5, 4.5) * valid[a:b, None] * trust
    if total % 2:
        g = np.concatenate([g, g[-1:]])
    pooled = (g[0::2] + g[1::2]) * 0.5
    del g
    # smooth over 1 adjacent band and 15ms; no reset at the slice boundary.
    gg = filt(filt(pooled, 1, 1), 3)
    return np.c_[gg, np.zeros(len(gg), dtype="f")]


def render(x, g):
    """Apply common gain to all channels by overlap-add of the residual."""
    start, end = 0, len(x)
    hop, win = 240, 3840
    if x.ndim != 2 or g.shape != ((len(x) + 239) // 240, B + 1):
        raise ValueError("Invalid audio or control shape")
    # Include every window intersecting the clip, including those centred outside the excerpt.
    n = end - start
    y = x[start:end].copy()
    w = hann(win, sym=False).astype("f")
    norm = (w * w).sum() / hop
    left = max(0, (start - win // 2) // hop - 1)
    right = min(len(g), (end + win // 2) // hop + 1)
    freq = np.fft.rfftfreq(win, 1 / RATE)
    centres = np.sqrt(edges[1:] * edges[:-1])
    knots = np.r_[0, centres, 17500]
    index = np.minimum(np.searchsorted(knots, freq, side="right") - 1, len(knots) - 2)
    frac = np.clip(
        (freq - knots[index]) / (knots[index + 1] - knots[index]), 0, 1
    ).astype("f")
    base = left * hop + hop // 2 - win // 2
    limit = base + (right - left - 1) * hop + win
    data = np.pad(
        x[max(0, base) : min(len(x), limit)],
        ((max(0, -base), max(0, limit - len(x))), (0, 0)),
    )
    frames = np.lib.stride_tricks.sliding_window_view(data, win, axis=0)[::hop]
    for i in range(left, right, 128):
        gg = g[i : min(i + 128, right)]
        if not np.any(gg):
            continue
        nodes = np.c_[gg[:, -1], gg]
        db = nodes[:, index] * (1 - frac) + nodes[:, index + 1] * frac
        delta = (10 ** (db / 20) - 1).astype("f")
        buf = frames[i - left : i - left + len(gg)]
        gain = irfft(rfft(buf * w, workers=2) * delta[:, None, :], workers=2) * w / norm
        for j, a in enumerate(gain):
            ix = (i + j) * hop + hop // 2 - win // 2 - start
            lo = max(0, -ix)
            hi = min(win, n - ix)
            if lo < hi:
                y[ix + lo : ix + hi] += a[:, lo:hi].T
    return y


def inspect_signal(
    x, seconds=0.5, reference=None, pooled=False, mode="center", pad=0.1
):
    """Return the measured profiles, support and proposed gains. No audio edits."""
    z, active, rms = profile(x.mean(1))
    ref_z, ref_mask = (
        (z, active) if reference is None else profile(reference.mean(1))[:2]
    )
    rails, counts, fallback = references(ref_z, ref_mask, seconds, pooled=pooled)
    g = gain(z, active, rms, rails, pad, mode)
    return dict(
        edges_hz=edges,
        hop_samples=120,
        z_db=z,
        active=active,
        rms_db=rms,
        bounds_db=rails,
        counts=counts,
        pooled=fallback,
        control_db=g[:, :B],
        sample_rate=RATE,
    )
