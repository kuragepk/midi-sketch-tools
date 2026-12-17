# SPDX-License-Identifier: Apache-2.0
"""SFZ（サンプルの音源の定義ファイル）を読んで、MIDI の 1 トラックを鳴らす小さなサンプラー。画面もプラグインも要らない。

  python sfz_sampler.py SRC_DIR SONG_ID TRACK SFZ OUT_DIR [--poly] [--transpose=0]

対応する書き方（素直な SFZ 向け）: <group>・<region>、sample、key / lokey / hikey、pitch_keycenter、lovel / hivel、
seq_length / seq_position（順番に替わる録音）、lorand / hirand（乱数で替わる録音）、ampeg_release、tune、volume、transpose。
CC の変調・#include・#define・LFO には対応しない。
- 音の高さは、録音の高さ（pitch_keycenter）との差だけ速さを変えて合わせる。合う録音が無い高さは、いちばん近い録音を使う。
- 既定は単音（ベース向け）: 次の音が来たら、前の音を 25ms で止める。--poly で重ねて鳴らす。
- 音符の終わりから ampeg_release 秒（無ければ 0.3 秒）で消す。強さは音量（強さの 1.3 乗）。
OUT_DIR/tracks/TRACK.wav に書く。
音源は入っていない。使う音源のライセンスを確かめること。
"""
import json
import pathlib
import re
import shutil
import sys

import numpy as np
import pretty_midi as pm
import soundfile as sf

SR = 48000
NOTE = {'c': 0, 'd': 2, 'e': 4, 'f': 5, 'g': 7, 'a': 9, 'b': 11}


def key_num(v):
    v = v.strip().lower()
    if re.fullmatch(r'-?\d+', v):
        return int(v)
    m = re.fullmatch(r'([a-g])(#|b)?(-?\d)', v)
    return NOTE[m.group(1)] + {'#': 1, 'b': -1, None: 0}[m.group(2)] + 12 * (int(m.group(3)) + 1)


def parse(path):
    path = pathlib.Path(path)
    text = re.sub(r'//[^\n]*', '', path.read_text(encoding='utf-8', errors='replace'))
    regions, group, cur, kind = [], {}, None, None
    for tok in re.split(r'(<\w+>)', text):
        if re.fullmatch(r'<\w+>', tok):
            if kind == 'region' and cur is not None:
                regions.append({**group, **cur})
            kind = tok[1:-1]
            cur = {}
            if kind == 'group':
                group = cur
            continue
        if cur is None:
            continue
        # sample= は空白を含む名前がありうるので、次の「名前=」か行の終わりまでを値にする
        for m in re.finditer(r'(\w+)=(.*?)(?=\s+\w+=|\s*$)', tok, flags=re.M):
            cur[m.group(1)] = m.group(2).strip()
    if kind == 'region' and cur is not None:
        regions.append({**group, **cur})
    out = []
    for r in regions:
        if 'sample' not in r:
            continue
        lo = key_num(r.get('lokey', r.get('key', '0')))
        hi = key_num(r.get('hikey', r.get('key', '127')))
        out.append({'file': path.parent / r['sample'].replace('\\', '/'), 'lo': lo, 'hi': hi,
                    'center': key_num(r.get('pitch_keycenter', r.get('key', str(lo)))),
                    'lovel': int(r.get('lovel', 0)), 'hivel': int(r.get('hivel', 127)),
                    'seq_len': int(r.get('seq_length', 1)), 'seq_pos': int(r.get('seq_position', 1)),
                    'lorand': float(r.get('lorand', 0)), 'hirand': float(r.get('hirand', 1)),
                    'release': float(r.get('ampeg_release', 0.3)), 'tune': float(r.get('tune', 0)), 'volume': float(r.get('volume', 0)),
                    'transpose': int(r.get('transpose', 0))})
    return out


def render(notes, sfz, total, mono=True, transpose=0, max_key=None):
    regs = [r for r in parse(sfz) if max_key is None or r['hi'] <= max_key]
    cache, counts = {}, {}
    rng = np.random.default_rng(3)
    y = np.zeros((total, 2))
    prev = None
    used = []
    for n in sorted(notes, key=lambda n: (n.start, n.pitch)):
        key = n.pitch + transpose
        cand = [r for r in regs if r['lo'] <= key <= r['hi'] and r['lovel'] <= n.velocity <= r['hivel']]
        if not cand:                                   # 合う録音が無い高さ・強さ: 高さがいちばん近い録音の組を使う
            near = min(regs, key=lambda r: (abs(r['center'] - key), abs((r['lovel'] + r['hivel']) / 2 - n.velocity)))
            cand = [r for r in regs if r['center'] == near['center'] and r['lovel'] == near['lovel']]
        c = counts.get(key, 0)
        counts[key] = c + 1
        u = float(rng.random())
        pick = [r for r in cand if r['seq_pos'] == (c % r['seq_len']) + 1 and r['lorand'] <= u < max(r['hirand'], r['lorand'] + 1e-9)] or \
               [r for r in cand if r['seq_pos'] == (c % r['seq_len']) + 1] or cand
        r = pick[0]
        if r['file'] not in cache:
            a, sr = sf.read(str(r['file']), always_2d=True)
            cache[r['file']] = (a.astype(np.float64), sr)
        a, sr = cache[r['file']]
        semis = key - r['center'] - r['transpose'] + r['tune'] / 100.0
        used.append(abs(key - r['center']))
        ratio = 2 ** (semis / 12) * sr / SR
        dur = n.end - n.start
        need = int((dur + r['release'] + 0.05) * SR)
        idx = np.arange(0, min(len(a) - 1, need * ratio), ratio)
        base = np.arange(len(a))
        seg = np.stack([np.interp(idx, base, a[:, ch if ch < a.shape[1] else 0]) for ch in (0, 1)], axis=1)
        seg *= (n.velocity / 127.0) ** 1.3 * 10 ** (r['volume'] / 20)
        i_end = int(dur * SR)
        if i_end < len(seg):
            k = len(seg) - i_end
            seg[i_end:] *= (np.linspace(1, 0, k) ** 2)[:, None]
        i0 = int(n.start * SR)
        if mono and prev is not None and prev[1] > i0:   # 単音: 前の音を 25ms で止める
            p0, p1, pseg = prev
            j0 = i0 - p0
            tail = pseg[j0:]
            f = int(0.025 * SR)
            g = np.concatenate([np.linspace(1, 0, min(f, len(tail))), np.zeros(max(0, len(tail) - f))])
            y[i0:p1] -= tail[: p1 - i0] * (1 - g[: p1 - i0])[:, None]
        i1 = min(total, i0 + len(seg))
        seg = seg[: i1 - i0]
        y[i0:i1] += seg
        prev = (i0, i1, seg)
    return y, {'regions': len(regs), 'files_used': len(cache), 'max_shift_semitones': int(max(used)) if used else 0,
               'mean_shift_semitones': round(float(np.mean(used)), 2) if used else 0}


def main(src, sid, track, sfz, out, mono=True, transpose=0):
    src, out = pathlib.Path(src), pathlib.Path(out)
    (out / 'tracks').mkdir(parents=True, exist_ok=True)
    for ext in ('mid', 'beats.json', 'plan.json', 'targets.json'):
        if (src / f'{sid}.{ext}').exists() and src != out:
            shutil.copyfile(src / f'{sid}.{ext}', out / f'{sid}.{ext}')
    m = pm.PrettyMIDI(str(src / f'{sid}.mid'))
    inst = next(i for i in m.instruments if i.name == track)
    total = int((max(n.end for n in inst.notes) + 3.0) * SR)
    y, info = render(inst.notes, sfz, total, mono, transpose)
    pk = float(np.abs(y).max())
    y *= 0.5 / pk
    wav = out / 'tracks' / f'{track}.wav'
    sf.write(str(wav), y.astype(np.float32), SR, subtype='PCM_24')
    (out / 'tracks' / f'{track}.json').write_text(json.dumps({'track': track, 'engine': 'sfz_sampler.py', 'sfz': str(sfz), 'mono': mono,
                                                             'transpose': transpose, 'notes': len(inst.notes), **info}, ensure_ascii=False, indent=1), encoding='utf-8')
    print(wav, '| 音', len(inst.notes), info)


if __name__ == '__main__':
    a = [v for v in sys.argv[1:] if not v.startswith('--')]
    tr = next((int(v.split('=')[1]) for v in sys.argv[1:] if v.startswith('--transpose=')), 0)
    main(a[0], a[1], a[2], a[3], a[4], mono='--poly' not in sys.argv, transpose=tr)
