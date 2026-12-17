# SPDX-License-Identifier: Apache-2.0
"""音を「見て・数で読む」道具（音を聴けない AI や、耳だけに頼りたくない人のための道具）。外へは何も送らない。

  python ears.py WAV [--sections=plan.json] [--out=DIR]

出すもの（DIR、既定は WAV の隣の ears/）:
- <名>.spec.png   スペクトログラム（ffmpeg の showspectrumpic。横が時間、縦が高さ、明るさが強さ）。
- <名>.ears.json  曲全体: 推定のテンポと調、大きさ。区間ごと: 大きさ・明るさ（重心）・高い帯域と低い帯域の割合・左右の広がり・
                  音の立ち上がりの密度。ぶつ切りの度合い: 鳴っている最中に 30〜250ms だけ途切れる「穴」の数と場所。
聴いた代わりにはならない。音色の好みや気持ちよさは分からない。分かるのは、途切れ・濁り・とがり・偏り・展開の形。
librosa・numpy・scipy・ffmpeg を使う。
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import librosa
import numpy as np
import soundfile as sf

FFMPEG = os.environ.get('FFMPEG') or shutil.which('ffmpeg') or 'ffmpeg'
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def db(v):
    return round(float(20 * np.log10(max(float(v), 1e-9))), 1)


def holes(mono, sr, lo_ms=30, hi_ms=250):
    """鳴っている最中の短い途切れ。10ms ごとの大きさが、その前後 1 秒の普通の大きさより 22dB 以上落ち、30〜250ms で戻る所"""
    hop = int(sr * 0.01)
    n = len(mono) // hop
    env = np.sqrt((mono[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
    e = 20 * np.log10(env)
    k = 100
    pad = np.pad(e, k, mode='edge')
    ref = np.array([np.percentile(pad[i:i + 2 * k + 1], 75) for i in range(0, n, 5)])
    ref = np.repeat(ref, 5)[:n]
    low = (e < ref - 22) & (ref > -50)
    out, i = [], 0
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]:
                j += 1
            ms = (j - i) * 10
            if lo_ms <= ms <= hi_ms and i > 0 and j < n:
                out.append({'at_sec': round(i * 0.01, 2), 'ms': ms})
            i = j
        else:
            i += 1
    return out


def band_share(mono, sr, lo, hi):
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    f = np.fft.rfftfreq(len(mono), 1 / sr)
    return round(float(spec[(f >= lo) & (f < hi)].sum() / (spec.sum() + 1e-20) * 100), 1)


def main(wav, sections=None, out=None):
    wav = pathlib.Path(wav)
    out = pathlib.Path(out) if out else wav.parent / 'ears'
    out.mkdir(parents=True, exist_ok=True)
    x, sr = sf.read(str(wav), always_2d=True)
    mono = x.mean(axis=1)
    dur = len(mono) / sr
    png = out / f'{wav.stem}.spec.png'
    subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-i', str(wav), '-lavfi',
                    'showspectrumpic=s=1500x560:legend=1:scale=log:fscale=log:color=magma:stop=16000', str(png)], check=True)
    y22 = librosa.resample(mono, orig_sr=sr, target_sr=22050)
    tempo = float(np.atleast_1d(librosa.beat.beat_track(y=y22, sr=22050)[0])[0])
    chroma = librosa.feature.chroma_cqt(y=y22, sr=22050).mean(axis=1)
    best = max(((float(np.corrcoef(np.roll(p, k), chroma)[0, 1]), f'{NAMES[k]} {m}') for k in range(12)
                for p, m in ((MAJ, 'major'), (MIN, 'minor'))))
    onsets = librosa.onset.onset_detect(y=y22, sr=22050, units='time')
    if sections and pathlib.Path(sections).exists():
        plan = json.loads(pathlib.Path(sections).read_text(encoding='utf-8'))
        secs = [(s['section'], s['start'], s['end']) for s in plan.get('sections', [])]
    else:
        secs = [(f'{i + 1}/12', dur * i / 12, dur * (i + 1) / 12) for i in range(12)]
    rows = []
    for name, a, b in secs:
        i0, i1 = int(a * sr), min(int(b * sr), len(mono))
        if i1 - i0 < sr // 2:
            continue
        seg, st = mono[i0:i1], x[i0:i1]
        cen = librosa.feature.spectral_centroid(y=seg, sr=sr).mean()
        mid, side = (st[:, 0] + st[:, 1]) / 2, (st[:, 0] - st[:, 1]) / 2
        rows.append({'section': name, 'from_sec': round(a, 1), 'to_sec': round(b, 1), 'rms_db': db(np.sqrt((seg ** 2).mean())),
                     'brightness_hz': int(cen), 'low_under_120hz_pct': band_share(seg, sr, 0, 120),
                     'high_over_5khz_pct': band_share(seg, sr, 5000, 20000),
                     'side_minus_mid_db': round(db(np.sqrt((side ** 2).mean())) - db(np.sqrt((mid ** 2).mean())), 1),
                     'onsets_per_sec': round(float(((onsets >= a) & (onsets < b)).sum() / (b - a)), 1)})
    hs = holes(mono, sr)
    rec = {'file': wav.name, 'duration_sec': round(dur, 2), 'tempo_estimate_bpm': round(tempo, 1), 'key_estimate': best[1],
           'key_confidence': round(best[0], 2), 'rms_db': db(np.sqrt((mono ** 2).mean())), 'peak_db': db(np.abs(x).max()),
           'holes_30_250ms': {'count': len(hs), 'per_minute': round(len(hs) / dur * 60, 1), 'first_20': hs[:20]},
           'sections': rows, 'spectrogram': str(png),
           'note': '聴いた代わりではない。途切れ・とがり・偏り・展開の形を数にしたもの。テンポと調は推定（倍や半分、平行調に外れることがある）'}
    (out / f'{wav.stem}.ears.json').write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: rec[k] for k in ('file', 'duration_sec', 'tempo_estimate_bpm', 'key_estimate', 'key_confidence')}, ensure_ascii=False))
    print('holes', rec['holes_30_250ms']['count'], '| per min', rec['holes_30_250ms']['per_minute'])
    for r in rows:
        print(f"  {r['section'][:14]:14s} {r['from_sec']:6.1f}-{r['to_sec']:6.1f} rms {r['rms_db']:6.1f} 明るさ {r['brightness_hz']:5d}Hz "
              f"低 {r['low_under_120hz_pct']:4.1f}% 高 {r['high_over_5khz_pct']:4.1f}% 広がり {r['side_minus_mid_db']:6.1f} 立ち上がり {r['onsets_per_sec']:4.1f}/s")
    print(png)


if __name__ == '__main__':
    a = [v for v in sys.argv[1:] if not v.startswith('--')]
    o = dict(v[2:].split('=', 1) for v in sys.argv[1:] if v.startswith('--') and '=' in v)
    main(a[0], o.get('sections'), o.get('out'))
