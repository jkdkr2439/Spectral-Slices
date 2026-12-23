import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from .core import RATE, inspect_signal, render
from .contrast import pair, loudness, ratio
from .guard import guard
from .viewer import write_viewer


def read(path):
    x, s = sf.read(path, always_2d=True)
    if x.shape[1] > 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a finite mono or stereo recording")
    if s != RATE:
        x = resample_poly(x, RATE, s, axis=0)
    return x


def main():
    p = argparse.ArgumentParser(
        description="Inspect and control speech spectral balance at 48 kHz"
    )
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("inspect", "balance", "pair", "guard"):
        c = sub.add_parser(action)
        c.add_argument("input", type=Path)
        c.add_argument("out", type=Path, help="A new or empty output folder")
        if action == "guard":
            c.add_argument("--dry", required=True, type=Path)
            c.add_argument("--start", type=float, default=0.0)
        elif action == "pair":
            c.add_argument("--ffmpeg", default="ffmpeg")
            c.add_argument(
                "--low",
                type=int,
                choices=(30, 70),
                default=30,
                help="First ratio in percent of the input (default 30)",
            )
        else:
            c.add_argument("--seconds", type=float, choices=(0.5, 1, 2), default=0.5)
            c.add_argument("--reference", type=Path)
            c.add_argument("--pooled", action="store_true")
            c.add_argument("--mode", choices=["edge", "center"], default="center")
            c.add_argument("--pad", type=float, default=0.1)
    a = p.parse_args()
    x = read(a.input)
    d = a.out
    if d.exists() and (not d.is_dir() or any(d.iterdir())):
        p.error("Output folder must be empty")
    report = dict(
        action=a.action, samples=len(x), sample_rate=RATE, channels=x.shape[1]
    )
    if a.action == "guard":
        y, levels = guard(read(a.dry), x, a.start)
        scale = float(min(1, 0.98 / max(1e-8, abs(y).max())))
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / "guarded.wav", y * scale, RATE, "PCM_24")
        np.save(d / "levels.npy", levels)
        report.update(start=a.start, sample_peak_scale=scale)
    elif a.action == "pair":
        y = pair(x, a.ffmpeg, low=a.low)
        d.mkdir(parents=True, exist_ok=True)
        ref = ratio(x)
        report.update(reference_ratio=ref, reference_lufs=loudness(x, a.ffmpeg))
        for key, v in y.items():
            f = d / f"{key}.wav"
            sf.write(f, v, RATE, "PCM_24")
            w = read(f)
            r = ratio(w)
            report[str(key)] = dict(
                ratio=r,
                percent=100 * r / ref,
                delta_db=float(10 * np.log10(r / ref)),
                lufs=loudness(w, a.ffmpeg),
            )
        report["delta_ratio_dB"] = float(
            10 * np.log10(report["130"]["ratio"] / report[str(a.low)]["ratio"])
        )
        report["gap_ms"] = 200
        sf.write(
            d / f"{a.low}-130.wav",
            np.vstack(
                [
                    read(d / f"{a.low}.wav"),
                    np.zeros((9600, x.shape[1])),
                    read(d / "130.wav"),
                ]
            ),
            RATE,
            "PCM_24",
        )
    else:
        if not np.isfinite(a.pad) or a.pad < 0:
            p.error("Pad must be finite and nonnegative")
        m = inspect_signal(
            x,
            a.seconds,
            read(a.reference) if a.reference else None,
            a.pooled,
            a.mode,
            a.pad,
        )
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "grid.npz", **m)
        write_viewer(d / "index.html", m)
        w = m["bounds_db"].shape[1]
        report.update(
            seconds=a.seconds,
            positions=w,
            frames=len(m["active"]),
            active_frames=int(m["active"].sum()),
            pooled_positions=int(m["pooled"].sum()),
            min_support=int(m["counts"].min()),
            mode=a.mode,
            pad=a.pad,
            external_reference=bool(a.reference),
        )
        if a.action == "balance":
            g = m["control_db"]
            y = render(x, np.c_[g, np.zeros(len(g))])
            scale = float(min(1, 0.98 / max(1e-8, abs(y).max())))
            report.update(sample_peak_scale=scale)
            sf.write(d / "balanced.wav", y * scale, RATE, "PCM_24")
    text = json.dumps(report, indent=2, allow_nan=False)
    (d / "report.json").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
