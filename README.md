# Spectral Slices

Inspect a change in speech timbre at one instant, compare it across slices and audition a bounded correction. The tool works offline on an existing recording. It needs no speech model, speaker profile or training corpus.

[Technical report v1.3 with audio (PDF)](https://github.com/jkdkr2439/Spectral-Slices/releases/download/report-v1.3/Spectral-Slices.pdf) · [Print PDF](https://github.com/jkdkr2439/Spectral-Slices/releases/download/report-v1.3/Spectral-Slices-print.pdf) · [Offline player, measurements and scripts (ZIP)](https://github.com/jkdkr2439/Spectral-Slices/releases/download/report-v1.3/Spectral-Slices-report.zip)

Two sentences sounded as if the narrator had switched microphones. Their RMS levels differed by just 0.08 dB, while the ratio of midrange to bass changed by 5.56 dB. The report follows that observation through the slice geometry, the array implementation and a test of what happens when speech drifts out of alignment.

### Listen in order

1. [The original Vietnamese recording](https://github.com/jkdkr2439/Spectral-Slices/releases/download/report-v1.3/01-Original.wav) — Listen for the change at 3.85 seconds that prompted the investigation.
2. [The Vietnamese editing example](https://github.com/jkdkr2439/Spectral-Slices/releases/download/report-v1.3/02-Pond-CD.wav) — Compare the last two words, “cái ao”, in C and D.
3. [The English illustration](https://github.com/jkdkr2439/Spectral-Slices/releases/download/report-v1.3/03-English-30-130.wav) — Hear one take at 30% and 130% of its original presence-to-bass power ratio. Both versions measure −17.38 LUFS.

If your PDF viewer hides attachments, extract the [report package](https://github.com/jkdkr2439/Spectral-Slices/releases/tag/report-v1.3) and open `Listen.html`.

## Run from this directory

Use Python 3.10+ with NumPy, SciPy and SoundFile. The listening-pair command also needs FFmpeg with the loudnorm filter. A local environment is recommended.

```sh
python -m pip install .
python -m spectral_slices inspect speech.wav out/view --seconds 0.5
python -m spectral_slices balance speech.wav out/edit --seconds 1 --mode edge
python -m spectral_slices guard out/edit/balanced.wav out/guard --dry speech.wav --start 0
python -m spectral_slices pair phrase.wav out/listen
python -m unittest discover -s tests
```

Each output folder must be new or empty. Use mono or stereo audio supported by libsndfile. The reader resamples to 48 kHz. Input files stay untouched. Stereo analysis uses the channel mean, so check for cancellation before using wide or phase-inverted mixtures.

### Inspect

Open `out/view/index.html` locally. Select a frequency band, click a horizontal offset, then advance through consecutive slices. The red probe lines up observations at the same offset. The point value is in dB relative to a 40 ms broadband reference. Delta is the signed difference from the center of the two half-means. The shaded interval represents the selected offset across the rows. Empty points have insufficient activity. Load the source file in the optional player to listen locally. Browser playback is approximate.

The stacked sheets are a geometric illustration. Analysis runs over a continuous waveform. For slice duration T the width is W = 400 T frames. Slice k, offset j and band b address Z[kW+j,b]. These are array indices. Equal offsets can land on different phonemes. Test multiple origins and compare with pooled references before drawing conclusions.

```python
import numpy as np
m = np.load("out/view/grid.npz")
w = len(m["counts"])
j, b = 124, 49
v = m["z_db"][j::w, b]
active = m["active"][j::w]
center = m["bounds_db"][:, j, b].mean()
print(v[active] - center)
```

The grid also includes band edges, RMS dB, active flags, reference counts, fallback flags and proposed controls every 5 ms. Use the stored floating-point arrays for analysis. The HTML display rounds to 0.01 dB. Generated grids and reports may carry private information and are excluded from source control.

### Balance

- `--seconds 0.5`, `1` or `2` groups 200, 400 or 800 positions. All modes sample every 2.5 ms. Eighty-five bands span 50 Hz to 16 kHz with 80, 40 and 20 ms Hann windows.
- By default active frames from the whole input form the reference, including future observations. For a separate reference use `--reference longer.wav`. Offset zero is the beginning of each file. Choose material with comparable timing and mic conditions.
- Each band uses the means of its lower and upper ranked halves, sharing an odd middle sample equally. Their midpoint equals the arithmetic mean in dB. Below 12 observations at a position the bounds fall back to all active frames. With fewer than 12 total active frames the program stops. For a short utterance all positions can be pooled. Check `pooled_positions` in report.json. Use `--pooled` to force the baseline.
- A 40 ms broadband gate at -44 dBFS and activity-normalized smoothing reduce noise sensitivity. Outside the bounds extended by `--pad 0.1` of their width, pull toward the center or use `--mode edge` for a milder correction. Weak bins receive smaller adjustments. The controller caps requests at ±4.5 dB and smooths them across frequency and time.
- The renderer adds a filtered residual to the original with the same control on each channel. Continuous overlap-add uses 80 ms windows. Sample peaks above 0.98 trigger global attenuation, recorded in the report. Balance and guard do not perform loudness matching. Match levels separately before evaluation.

### Guard

Compare an aligned dry file with the edited input. The recordings must have the same channel count, length, words and timing. Pass the edited file first. When both mid/bass and presence/bass fall, the safeguard adds a bounded correction and follows local energy. `--start` is an optional trigger time in seconds. Smoothing can reach earlier samples. The command writes guarded.wav and levels.npy. It cannot recover missing words, clipped samples or speaker identity.

### Listening pair

For a short audible phrase, `pair` produces 30.wav, 130.wav, 30-130.wav and a measurement report. Use `--low 70` for a subtler comparison or `--ffmpeg PATH` to select the executable. A smooth whole-file tilt targets 0.30 and 1.30 times the original ratio of 1,500–4,500 Hz power to 80–300 Hz power. The default pair spans 6.37 dB in that ratio. Welch estimates use 60 ms windows and 5 ms hops. The command matches integrated loudness and leaves common peak headroom. These percentages describe a physical power ratio. Perceived clarity depends on speech, playback and the listener.

### Limits

Offline and memory-resident. Start with a short excerpt. Check the measured output and listen to clean regions as well as suspected changes. The thresholds are engineering defaults. An excursion alone cannot distinguish microphone drift, articulation, emphasis or a synthesis defect. The viewer contains a quantized representation of the recording's spectrum. Share it only when appropriate.
