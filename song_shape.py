# SPDX-License-Identifier: Apache-2.0
"""The shape of a song: where it is quiet, where it builds, where it drops, and a beat list for a game or a video.

  python song_shape.py IN.wav BPM OUT.json

Measures loudness and low-end energy per half second, the deepest dip (the break), the biggest jump in low-end
energy after it (the drop), and a contrast figure (loud part minus quiet part, in dB). Also writes the beat times
with a 0-1 intensity per beat and a section name. beat_video.py reads this file.

These are signal figures, not a judgement of quality.
"""
import json
import sys

import librosa
import numpy as np

SR = 22050
HOP = 512
STEP_S = 0.5


def frames_to_steps(values: np.ndarray, sr: int, hop: int, step_s: float) -> np.ndarray:
    per = max(1, int(round(step_s * sr / hop)))
    n = len(values) // per
    return values[: n * per].reshape(n, per).mean(axis=1)


def db(x: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(x, 1e-10))


def shape(path: str, bpm: float) -> dict:
    y, sr = librosa.load(path, sr=SR, mono=True)
    duration = len(y) / sr
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    spec = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low = spec[freqs < 150].sum(axis=0)
    high = spec[freqs > 4000].sum(axis=0)
    loud = db(frames_to_steps(rms ** 2, sr, HOP, STEP_S))
    low_db = db(frames_to_steps(low, sr, HOP, STEP_S))
    high_db = db(frames_to_steps(high, sr, HOP, STEP_S))
    times = np.arange(len(loud)) * STEP_S

    # smooth over 2 s so a single snare does not count as a section
    k = max(1, int(2 / STEP_S))
    smooth = np.convolve(low_db, np.ones(k) / k, mode="same")
    edge = int(4 / STEP_S)  # ignore the first and last 4 s (fade in, fade out)
    inner = slice(edge, max(edge + 1, len(smooth) - edge))
    break_i = edge + int(np.argmin(smooth[inner])) if len(smooth) > 2 * edge else int(np.argmin(smooth))
    jumps = np.diff(smooth)
    after = jumps[break_i:]
    drop_i = break_i + int(np.argmax(after)) + 1 if len(after) else None

    loud_sorted = np.sort(loud)
    q = max(1, len(loud_sorted) // 5)
    contrast = float(loud_sorted[-q:].mean() - loud_sorted[:q].mean())

    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=128, start_bpm=bpm, units="frames")
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=128)
    found = float(np.atleast_1d(tempo)[0])
    # A 140 BPM song can come back as 187 (4/3 of it). When the tracker lands on a simple multiple of
    # the asked tempo, track again with a tight prior at the asked tempo and keep whichever is closer to it.
    folded = found
    for ratio in (0.5, 2 / 3, 0.75, 4 / 3, 1.5, 2.0):
        if abs(found / ratio - bpm) < abs(folded - bpm):
            folded = found / ratio
    if abs(folded - bpm) < abs(found - bpm) and abs(found - bpm) / bpm > 0.1:
        t2, f2 = librosa.beat.beat_track(y=y, sr=sr, hop_length=128, start_bpm=bpm, tightness=400, units="frames")
        if abs(float(np.atleast_1d(t2)[0]) - bpm) < abs(found - bpm):
            tempo, beat_frames = t2, f2
            beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=128)
    lo, hi = float(smooth.min()), float(smooth.max())
    beats = []
    for t in beat_times:
        i = min(len(smooth) - 1, int(t / STEP_S))
        intensity = 0.0 if hi == lo else (float(smooth[i]) - lo) / (hi - lo)
        if drop_i is not None and i >= drop_i and intensity >= 0.6:
            section = "drop"
        elif i < break_i and i >= break_i - int(8 / STEP_S) and high_db[i] > np.median(high_db):
            section = "build"
        elif intensity < 0.3:
            section = "break"
        else:
            section = "body"
        beats.append({"t": round(float(t), 3), "intensity": round(intensity, 2), "section": section})

    return {
        "file": path,
        "duration_s": round(duration, 2),
        "bpm_asked": bpm,
        "bpm_found": round(float(np.atleast_1d(tempo)[0]), 2),
        "bpm_first_guess": round(found, 2),
        "contrast_db": round(contrast, 1),
        "break_at_s": round(float(times[break_i]), 1),
        "drop_at_s": None if drop_i is None else round(float(times[min(drop_i, len(times) - 1)]), 1),
        "drop_jump_db": None if drop_i is None else round(float(smooth[min(drop_i, len(smooth) - 1)] - smooth[break_i]), 1),
        "per_half_second": {"t": [round(float(t), 1) for t in times],
                            "loudness_db": [round(float(v), 1) for v in loud],
                            "low_db": [round(float(v), 1) for v in low_db],
                            "high_db": [round(float(v), 1) for v in high_db]},
        "beats": beats,
        "note": "signal figures only; nobody listened",
    }


def spark(values: list[float]) -> str:
    bars = "▁▂▃▄▅▆▇█"
    lo, hi = min(values), max(values)
    return "".join(bars[0 if hi == lo else int((v - lo) / (hi - lo) * 7)] for v in values)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    out = shape(argv[0], float(argv[1]))
    with open(argv[2], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    sections = {}
    for b in out["beats"]:
        sections[b["section"]] = sections.get(b["section"], 0) + 1
    print(f"{out['file']}: {out['duration_s']} s, bpm {out['bpm_found']} (asked {out['bpm_asked']}), "
          f"contrast {out['contrast_db']} dB, break {out['break_at_s']} s, drop {out['drop_at_s']} s "
          f"(+{out['drop_jump_db']} dB), beats {sections}")
    print("low end per 0.5 s:", spark(out["per_half_second"]["low_db"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
