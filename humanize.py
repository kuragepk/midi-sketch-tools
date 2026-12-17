# SPDX-License-Identifier: Apache-2.0
"""MIDI に「人が弾いた感じ」を足す。

  python humanize.py SONG_DIR SONG_ID [--seed=1] [--yoin]

--yoin（伸びと余韻を強める）: 置き場は SONG_DIR/yoin/。撥弦をもっと長く鳴らし、フレーズの終わりの音を伸ばし、
吹く楽器の長い音にふくらみ（CC11）と遅れて掛かるビブラート（CC1）を入れる。
SONG_DIR/SONG_ID.mid → SONG_DIR/live/SONG_ID.mid（と beats.json・plan.json・targets.json の写し）。元の MIDI は変えない。
やること（乱数は種を固定。何度流しても同じ）:
1. 音の長さ: ぶつ切りを減らす。撥弦（三味線・琴）は次の音まで鳴らす（最長 0.7 秒）。吹く楽器とリードは、次の音が近ければ
   少し重ねてつなぐ（レガート）。ベースは次の音の手前まで伸ばす。キメの後の無音（最後の 1 拍）には掛からないようにする。
2. 強さ: フレーズの山（小節の中でゆるく上下）と小さなばらつきを足す。拍の頭の強調は残す。ドラムはハットに強弱の交互。
3. 時刻: 旋律と和音の楽器だけ、数ミリ秒のばらつき。和音は低い音から順に少しずらす（つま弾き）。
   **ドラム・太鼓・ベースは動かさない**（音ゲーの拍は格子のまま。拍の表は元のものを使う）。
4. 響き: 楽器ごとに残響（CC91）とコーラス（CC93）の送りを入れる。吹く楽器にはゆるいビブラート（CC1）。
値は目安。聞いて、強すぎ・弱すぎを直して使う。
"""
import json
import pathlib
import shutil
import sys

import numpy as np
import pretty_midi as pm

PLUCK = {'shamisen', 'koto', 'kane'}
WIND = {'shakuhachi', 'shinobue', 'lead synth'}
CHORD = {'koto', 'piano', 'pad'}
FIXED = {'drums', 'taiko', 'synth bass', 'riser'}          # 時刻を動かさない
SEND = {'shamisen': (70, 0), 'koto': (80, 10), 'shakuhachi': (95, 0), 'shinobue': (90, 0), 'piano': (75, 0),
        'lead synth': (70, 30), 'pad': (90, 40), 'kane': (85, 0), 'taiko': (60, 0), 'synth bass': (15, 0), 'riser': (80, 0)}


def main(d, sid, seed=1, yoin=False):
    d = pathlib.Path(d)
    out = d / ('yoin' if yoin else 'live')
    out.mkdir(exist_ok=True)
    m = pm.PrettyMIDI(str(d / f'{sid}.mid'))
    b = json.loads((d / f'{sid}.beats.json').read_text(encoding='utf-8'))
    beat = 60.0 / b['bpm_nominal']
    s16, bar, off = beat / 4, beat * 4, b['beats'][0]
    rng = np.random.default_rng(seed)
    stats, same_pitch_cut = {}, {}
    for inst in m.instruments:
        n = inst.name
        notes = sorted(inst.notes, key=lambda x: (x.start, x.pitch))
        if inst.is_drum:
            for k, x in enumerate(notes):
                if x.pitch in (42, 44):                       # 閉じたハット: 強弱を交互に＋ばらつき
                    slot = int(round((x.start - off) / s16))
                    x.velocity = int(np.clip(x.velocity * (1.0 if slot % 4 == 2 else 0.82) + rng.normal(0, 5), 20, 127))
                elif x.pitch in (38, 39):
                    x.velocity = int(np.clip(x.velocity + rng.normal(0, 4), 30, 127))
            inst.control_changes.append(pm.ControlChange(91, 40, 0.0))
            stats[n] = {'notes': len(notes)}
            continue
        rev, cho = SEND.get(n, (70, 0))
        inst.control_changes += [pm.ControlChange(91, rev, 0.0), pm.ControlChange(93, cho, 0.0)]
        if n in WIND:
            inst.control_changes.append(pm.ControlChange(1, 35 if n != 'lead synth' else 15, 0.0))
        starts = sorted({round(x.start, 4) for x in notes})
        nxt = {s: (starts[i + 1] if i + 1 < len(starts) else None) for i, s in enumerate(starts)}
        longer = swell = 0
        for x in notes:
            s0 = round(x.start, 4)
            ln = x.end - x.start
            gap_to_next = (nxt[s0] - x.start) if nxt[s0] is not None else None
            # 最後の 1 拍の無音（キメの後・サビ前）を越えて伸ばさない: 小節の終わりの 1 拍に掛かる伸ばしは、元の長さのまま
            bar_pos = (x.start - off) % bar
            limit_end = x.start - bar_pos + bar - beat if bar_pos < bar - beat else x.end
            new_end = x.end
            if n in PLUCK:
                new_end = x.start + min(1.8 if yoin else 0.7, max(ln, (gap_to_next or 0.5) * 0.98, 0.9 if yoin else 0.0))
            elif n in WIND or n == 'piano':
                if gap_to_next is not None and gap_to_next <= (1.05 * beat if yoin else 2.5 * s16):   # 1 拍までの間はつなぐ
                    new_end = x.start + gap_to_next + 0.012                      # 少し重ねてつなぐ
                else:
                    new_end = x.start + (max(ln, min(ln * 2.2, ln + 1.5 * beat)) if yoin else max(ln, min(ln * 1.5, 0.5)))
            elif n == 'pad' and yoin and gap_to_next is not None:
                new_end = x.start + max(ln, min(gap_to_next + 0.05, ln + beat))
            elif n == 'synth bass':
                if gap_to_next is not None:
                    new_end = x.start + max(ln, gap_to_next * 0.92)
            if new_end > x.end:
                # 次の区間が無音（次の音まで 3 拍以上あく）なら、元の終わり + 少しだけ
                if gap_to_next is None or gap_to_next > 3 * beat:
                    new_end = min(new_end, x.end + (beat if yoin else 0.15))
                # 次の音が 1 拍以内に続く（フレーズの途中）なら、小節の終わりの決まりは掛けない。
                # 本当の休みの前だけ守る
                if yoin and gap_to_next is not None and gap_to_next <= 1.05 * beat:
                    pass
                elif x.end <= limit_end:
                    new_end = min(new_end, max(x.end, limit_end))
                else:
                    new_end = x.end
                if new_end > x.end + 1e-4:
                    longer += 1
                x.end = new_end
        if yoin and n in WIND:
            # 伸び: 長い音は、息を入れてふくらませ（CC11）、少し遅れてビブラートを掛ける（CC1）
            base_mod = 35 if n != 'lead synth' else 15
            inst.control_changes.append(pm.ControlChange(11, 108, 0.0))
            for x in notes:
                ln = x.end - x.start
                if ln < 0.42:
                    continue
                for f, v in ((0.0, 92), (0.25, 110), (0.6, 127), (0.85, 118), (1.0, 104)):
                    inst.control_changes.append(pm.ControlChange(11, v, x.start + ln * f))
                inst.control_changes += [pm.ControlChange(1, 8, x.start), pm.ControlChange(1, base_mod + 30, x.start + min(0.3, ln * 0.45)),
                                         pm.ControlChange(1, base_mod, x.end)]
                swell += 1
        if yoin and n == 'lead synth':
            for x in notes:                      # 高い音ほど弱く（とがりを抑える。G6 から上、半音ごとに 2.5%）
                if x.pitch > 91:
                    x.velocity = int(max(40, x.velocity * (1 - 0.025 * (x.pitch - 91))))
        # 強さ: 小節の中のゆるい山 + ばらつき
        for x in notes:
            ph = ((x.start - off) % (2 * bar)) / (2 * bar)
            shape = 1.0 + 0.08 * np.sin(np.pi * ph)
            x.velocity = int(np.clip(x.velocity * shape + rng.normal(0, 4.5), 25, 127))
        # 時刻: 旋律と和音だけ
        if n not in FIXED:
            by_start = {}
            for x in notes:
                by_start.setdefault(round(x.start, 4), []).append(x)
            for s0, group in by_start.items():
                shift = float(rng.uniform(-0.005, 0.007))
                group.sort(key=lambda x: x.pitch)
                for k, x in enumerate(group):
                    strum = 0.009 * k if (n in CHORD and len(group) > 1) else 0.0
                    ln = x.end - x.start
                    x.start = max(0.0, x.start + shift + strum)
                    x.end = max(x.start + 0.03, x.start + ln - strum)
        # 同じ高さの音が重なると、前の音の「離す」が後の音を切ってしまう。
        # 伸ばした音は、同じ高さの次の音の手前で止める
        last, cut = {}, 0
        for x in sorted(notes, key=lambda x: x.start):
            a = last.get(x.pitch)
            if a is not None and a.end > x.start - 0.004:
                a.end = max(a.start + 0.02, x.start - 0.004)
                cut += 1
            last[x.pitch] = x
        same_pitch_cut[n] = cut
        inst.notes = sorted(notes, key=lambda x: (x.start, x.pitch))
        inst.control_changes.sort(key=lambda c: c.time)
        stats[n] = {'notes': len(notes), 'lengthened': longer, 'swells': swell}
    m.write(str(out / f'{sid}.mid'))
    for ext in ('beats.json', 'plan.json', 'targets.json'):
        if (d / f'{sid}.{ext}').exists():
            shutil.copyfile(d / f'{sid}.{ext}', out / f'{sid}.{ext}')
    (out / f'{sid}.humanize.json').write_text(json.dumps({'seed': seed, 'tracks': stats, 'fixed_timing': sorted(FIXED),
                                                         'reverb_chorus_send': SEND}, ensure_ascii=False, indent=1), encoding='utf-8')
    print(sid, {k: v.get('lengthened') for k, v in stats.items() if 'lengthened' in v})


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    seed = next((int(x.split('=')[1]) for x in sys.argv[1:] if x.startswith('--seed=')), 1)
    main(a[0], a[1], seed, '--yoin' in sys.argv)
