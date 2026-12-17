# SPDX-License-Identifier: Apache-2.0
"""単音でつながるリードのシンセ（自作）。グライド（音程が滑る）と、打ち直さないレガートを、画面なしで鳴らす。

  python glide_synth.py SRC_DIR SONG_ID TRACK OUT_DIR [--glide=0.06] [--bright=0]

SRC_DIR/SONG_ID.mid の TRACK を読み、OUT_DIR/tracks/TRACK.wav に書く。
作り:
- 声部: 同時に鳴る音（オクターブの重ね）は、下から順に別の声部にする。声部ごとに 1 本の線。
- 音程: 前の音が鳴っているうち（か、切れてすぐ 30ms 以内）に次の音が来たら、--glide 秒で滑ってつながる。離れていれば跳ぶ。
- 音量: フレーズの頭だけ立ち上がる（12ms）。つながる音は打ち直さず、強さだけなめらかに移る。消え際 0.3 秒。
- 波: 丸いのこぎり（倍音 1/h^1.6）を足し合わせで作る。18kHz を超える倍音は鳴らさない（折り返しの雑音なし）。3 本を少しずらして左右に。
- 1 オクターブ下にサイン。フィルターは 24dB のローパスで、音の高さに半分ついていき、フレーズの頭で開いて 0.35 秒で落ち着く。
- ビブラート: 5.5Hz。音が 0.25 秒続いてから 0.5 秒かけて入る（長い音だけ揺れる）。
こだまと残響は入れない。聞いて決めた値ではない。
"""
import json
import pathlib
import shutil
import sys

import numpy as np
import pretty_midi as pm
import soundfile as sf
from scipy.signal import butter, sosfilt, sosfilt_zi

SR = 48000
H = 48                                             # 足し合わせる倍音の数の上限


def voices(notes):
    """同時に始まる音を下から順に声部へ。声部ごとの音の列を返す"""
    groups, cur = [], []
    for n in sorted(notes, key=lambda n: (n.start, n.pitch)):
        if cur and n.start - cur[0].start > 0.03:
            groups.append(cur)
            cur = []
        cur.append(n)
    if cur:
        groups.append(cur)
    k = max(len(g) for g in groups)
    return [[g[i] for g in groups if len(g) > i] for i in range(k)]


def curves(line, total, glide):
    """1 声部の、サンプルごとの 高さ（MIDI の番号）・音量の包み・フィルター用の包み・ビブラートの深さ"""
    pitch = np.zeros(total)
    amp = np.zeros(total)
    fenv = np.zeros(total)
    vib = np.zeros(total)
    a_att, a_rel = int(0.012 * SR), 0.3
    prev = None
    level = 0.0
    for n in line:
        i0, i1 = int(n.start * SR), min(int(n.end * SR), total)
        if i1 <= i0:
            continue
        tied = prev is not None and n.start <= prev.end + 0.03
        vel = (n.velocity / 127) ** 1.2
        t = np.arange(i1 - i0) / SR
        if tied:                                    # 滑ってつながる: 高さは指数で寄る、音量は打ち直さず 40ms で移る
            p0 = pitch[i0 - 1] if i0 > 0 else n.pitch
            pitch[i0:i1] = n.pitch + (p0 - n.pitch) * np.exp(-t / (glide / 2.3))
            amp[i0:i1] = vel + (level - vel) * np.exp(-t / 0.04)
            fenv[i0:i1] = np.maximum(fenv[i0:i1], 0.35 * np.exp(-t / 0.2))
        else:                                       # フレーズの頭: 跳ぶ、立ち上がる、フィルターが開く
            pitch[i0:i1] = n.pitch
            amp[i0:i1] = vel * np.minimum(1.0, t / (a_att / SR))
            fenv[i0:i1] = np.exp(-t / 0.35)
        level = float(amp[i1 - 1])
        vib[i0:i1] = np.clip((t - 0.25) / 0.5, 0, 1)
        r1 = min(total, i1 + int(1.5 * SR))         # 消え際（次の音がつながれば、上の代入で上書きされる）
        tr = np.arange(r1 - i1) / SR
        amp[i1:r1] = level * np.exp(-tr / (a_rel / 2.3))
        pitch[i1:r1] = pitch[i1 - 1]
        fenv[i1:r1] = fenv[i1 - 1] * np.exp(-tr / 0.2)
        vib[i1:r1] = vib[i1 - 1]
        prev = n
    return pitch, amp, fenv, vib


def osc(freq, amps_pow, phase0=0.0):
    """倍音の足し合わせ。freq はサンプルごとの Hz。18kHz を超える倍音は 2kHz かけて消す"""
    ph = phase0 + 2 * np.pi * np.cumsum(freq) / SR
    y = np.zeros(len(freq))
    for h in range(1, H + 1):
        m = np.clip((18000.0 - h * freq) / 2000.0, 0.0, 1.0)
        if not m.any():
            break
        y += np.sin(h * ph) * m * ((-1) ** (h + 1)) / h ** amps_pow
    return y


def lowpass_tv(x, cutoff, block=64):
    """時間で変わるローパス（24dB）。64 サンプルごとに係数を替え、フィルターの状態は引き継ぐ"""
    y = np.empty_like(x)
    zi = None
    for i in range(0, len(x), block):
        fc = float(np.clip(cutoff[i], 80.0, 16000.0))
        sos = butter(4, fc, btype='low', fs=SR, output='sos')
        if zi is None:
            zi = sosfilt_zi(sos) * 0.0
        y[i:i + block], zi = sosfilt(sos, x[i:i + block], zi=zi)
    return y


def render(notes, total, glide=0.06, bright=0.0):
    out = np.zeros((total, 2))
    t = np.arange(total) / SR
    for vi, line in enumerate(voices(notes)):
        pitch, amp, fenv, vib = curves(line, total, glide)
        on = np.flatnonzero(amp > 1e-5)
        if len(on) == 0:
            continue
        a, b = on[0], on[-1] + 1
        sl = slice(a, b)
        p = pitch[sl] + 0.12 * vib[sl] * np.sin(2 * np.pi * 5.5 * t[sl])          # ビブラートは 12 セント
        f = 440.0 * 2 ** ((p - 69) / 12)
        mono = np.zeros(b - a)
        side = np.zeros(b - a)
        for det, pan, ph in ((0.0, 0.0, 0.0), (0.07, 0.7, 1.3), (-0.07, -0.7, 2.6)):   # 3 本、±7 セント、左右に
            o = osc(f * 2 ** (det / 12), 1.6, ph)
            mono += o * (1.0 if det == 0 else 0.6)
            side += o * pan * 0.6
        sub = np.sin(2 * np.pi * np.cumsum(f / 2) / SR) * 0.45                    # 1 オクターブ下のサイン
        cut = 440.0 * 2 ** ((92 + bright + 0.5 * (p - 60) + 26 * fenv[sl] - 69) / 12)
        m = lowpass_tv(mono + sub, cut) * amp[sl]
        s = lowpass_tv(side, cut) * amp[sl]
        g = 1.0 if vi == 0 else 0.7
        out[sl, 0] += (m + s) * g
        out[sl, 1] += (m - s) * g
    return out


def main(src, sid, track, out, glide=0.06, bright=0.0):
    src, out = pathlib.Path(src), pathlib.Path(out)
    (out / 'tracks').mkdir(parents=True, exist_ok=True)
    for ext in ('mid', 'beats.json', 'plan.json', 'targets.json'):
        if (src / f'{sid}.{ext}').exists() and src != out:
            shutil.copyfile(src / f'{sid}.{ext}', out / f'{sid}.{ext}')
    m = pm.PrettyMIDI(str(src / f'{sid}.mid'))
    inst = next(i for i in m.instruments if i.name == track)
    total = int((max(n.end for n in inst.notes) + 2.5) * SR)
    y = render(inst.notes, total, glide, bright)
    pk = float(np.abs(y).max())
    y *= 0.5 / pk
    wav = out / 'tracks' / f'{track}.wav'
    sf.write(str(wav), y.astype(np.float32), SR, subtype='PCM_24')
    lines = voices(inst.notes)
    tied = sum(1 for ln in lines for a, b in zip(ln, ln[1:]) if b.start <= a.end + 0.03)
    (out / 'tracks' / f'{track}.json').write_text(json.dumps({
        'track': track, 'engine': 'glide_synth.py（単音・レガート・グライド）', 'glide_sec': glide, 'bright': bright,
        'notes': len(inst.notes), 'voices': len(lines), 'glided_joins': tied, 'note': 'こだまと残響は入れていない。聞いて決めた値ではない'},
        ensure_ascii=False, indent=1), encoding='utf-8')
    print(wav, '| notes', len(inst.notes), '| voices', len(lines), '| 滑ってつながる所', tied, '| peak before', round(pk, 2))


if __name__ == '__main__':
    a = [v for v in sys.argv[1:] if not v.startswith('--')]
    o = dict(v[2:].split('=', 1) for v in sys.argv[1:] if v.startswith('--') and '=' in v)
    main(a[0], a[1], a[2], a[3], float(o.get('glide', 0.06)), float(o.get('bright', 0)))
