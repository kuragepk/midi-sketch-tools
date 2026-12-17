# SPDX-License-Identifier: Apache-2.0
"""MIDI の中の「きつい音のぶつかり」を数える・直す。

  python clash.py find SONG.mid BPM [--top=15]
  python clash.py fix SRC_DIR SONG_ID OUT_DIR

きつい、と数えるのは 2 つ: (1) 隣り合う半音（高さの差がちょうど 1）、(2) 上の音が下の音の半音上の高さ（短 9 度の類。
差を 12 で割った余りが 1）。どちらも 0.4 拍以上、同時に鳴っている所。長 7 度（上の音が半音下の高さ。メジャー 7 の響き）は
色として使うことが多いので数えない。経過音の短いぶつかりも数えない。聴いた代わりではない（わざとの所もありうる）。
fix: きつい所で、伴奏の側の音（下の PRIORITY の小さいほう）を、ぶつかりが始まる所で止める（ぶつかりの中で始まる音は消す）。
旋律とベースは変えない。直した所は OUT_DIR/SONG_ID.clash_fix.json に残す。beats・plan・targets は写す。
"""
import json
import pathlib
import shutil
import sys

import pretty_midi as pm

SKIP = {'drums', 'taiko', 'riser'}
PRIORITY = {'pad': 0, 'piano': 1, 'koto': 2, 'kane': 3, 'lead synth': 5, 'shamisen': 6, 'shakuhachi': 7, 'shinobue': 7, 'synth bass': 9}


def find(m, bpm, min_beats=0.4):
    beat = 60.0 / bpm
    notes = [(n.start, n.end, n.pitch, i.name, n) for i in m.instruments if not i.is_drum and i.name not in SKIP for n in i.notes]
    notes.sort(key=lambda t: (t[0], t[1], t[2]))
    out = []
    for a in range(len(notes)):
        s1, e1, p1, n1, o1 = notes[a]
        for b in range(a + 1, len(notes)):
            s2, e2, p2, n2, o2 = notes[b]
            if s2 >= e1:
                break
            if n1 == n2:
                continue
            ov = min(e1, e2) - s2
            hi, lo = max(p1, p2), min(p1, p2)
            if ov >= min_beats * beat and (hi - lo == 1 or (hi - lo) % 12 == 1):
                out.append({'bar': int(s2 / (4 * beat)) + 1, 'at_sec': round(float(s2), 2), 'beats': round(float(ov / beat), 2),
                            'a': f'{n1} {pm.note_number_to_name(p1)}', 'b': f'{n2} {pm.note_number_to_name(p2)}', '_': (n1, o1, n2, o2, s2)})
    return out


def fix(src, sid, out):
    src, out = pathlib.Path(src), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    b = json.loads((src / f'{sid}.beats.json').read_text(encoding='utf-8'))
    m = pm.PrettyMIDI(str(src / f'{sid}.mid'))
    before = find(m, b['bpm_nominal'])
    done, left, kill = [], [], set()
    for c in before:
        n1, o1, n2, o2, at = c['_']
        w, o = (n1, o1) if PRIORITY.get(n1, 4) <= PRIORITY.get(n2, 4) else (n2, o2)      # 弱い側（伴奏）
        other = n2 if w == n1 else n1
        rec = {k: v for k, v in c.items() if k != '_'}
        if PRIORITY.get(w, 4) >= 5:                    # 旋律どうし・ベース: 触らない
            left.append(rec)
            continue
        if o.start >= at - 1e-4:                        # ぶつかりの中で始まる伴奏の音: 消す
            kill.add(id(o))
            rec['fix'] = f'{w} の音を消した（相手は {other}）'
        else:                                           # 先に鳴っていた伴奏の音: ぶつかりの手前で止める
            o.end = max(o.start + 0.03, at - 0.01)
            rec['fix'] = f'{w} の音をぶつかりの手前で止めた（相手は {other}）'
        done.append(rec)
    for i in m.instruments:
        i.notes = [n for n in i.notes if id(n) not in kill]
    m.write(str(out / f'{sid}.mid'))
    for ext in ('beats.json', 'plan.json', 'targets.json'):
        if (src / f'{sid}.{ext}').exists():
            shutil.copyfile(src / f'{sid}.{ext}', out / f'{sid}.{ext}')
    after = find(pm.PrettyMIDI(str(out / f'{sid}.mid')), b['bpm_nominal'])
    (out / f'{sid}.clash_fix.json').write_text(json.dumps({'before': len(before), 'fixed': done, 'left_as_is': left, 'after': len(after)},
                                                         ensure_ascii=False, indent=1), encoding='utf-8')
    print(sid, 'きついぶつかり', len(before), '→', len(after), '| 直した', len(done), '| 触らなかった', len(left))


if __name__ == '__main__':
    if sys.argv[1] == 'fix':
        fix(*sys.argv[2:5])
    else:
        top = next((int(x.split('=')[1]) for x in sys.argv if x.startswith('--top=')), 15)
        r = find(pm.PrettyMIDI(sys.argv[2]), float(sys.argv[3]))
        print(len(r), 'harsh clashes')
        for c in sorted(r, key=lambda c: -c['beats'])[:top]:
            print(' ', {k: v for k, v in c.items() if k != '_'})
