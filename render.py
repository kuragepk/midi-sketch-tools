# SPDX-License-Identifier: Apache-2.0
"""MIDI を下書きの音（WAV）にする。FluidSynth と SoundFont を使う。オフラインの書き出しだけ。

  python render.py SONG_DIR SONG_ID --sf2=FILE.sf2 [--gain=0.6]

SONG_DIR/SONG_ID.mid と SONG_ID.beats.json → SONG_ID_draft.wav（48kHz、ステレオ）。終わりの無音を詰め、最後の音の後に
0.4 秒だけ残す。beats.json の duration と file を書き換える。SoundFont は環境変数 SOUNDFONT、FluidSynth は
FLUIDSYNTH でも指定できる。ffmpeg も要る。
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

FFMPEG = os.environ.get('FFMPEG') or shutil.which('ffmpeg') or 'ffmpeg'
FLUID = os.environ.get('FLUIDSYNTH') or shutil.which('fluidsynth') or 'fluidsynth'


def main(argv):
    d, sid = pathlib.Path(argv[0]), argv[1]
    gain = next((a.split('=')[1] for a in argv if a.startswith('--gain=')), '0.6')
    sf2 = next((a.split('=', 1)[1] for a in argv if a.startswith('--sf2=')), os.environ.get('SOUNDFONT'))
    if not sf2:
        print('SoundFont を --sf2= か環境変数 SOUNDFONT で指定する')
        return 2
    raw = d / f'{sid}_raw.wav'
    out = d / f'{sid}_draft.wav'
    r = subprocess.run([FLUID, '-n', '-i', '-q', '-F', str(raw), '-r', '48000', '-g', gain, sf2, str(d / f'{sid}.mid')],
                       capture_output=True, text=True)
    if r.returncode != 0 or not raw.exists():
        print(r.stdout[-500:], r.stderr[-500:])
        return 1
    b = json.loads((d / f'{sid}.beats.json').read_text(encoding='utf-8'))
    end = b['beats'][-1] + 60.0 / b['bpm_nominal'] * 2      # 最後の一撃から 2 拍で消す（一撃で止める）
    fade = 60.0 / b['bpm_nominal']
    subprocess.run([FFMPEG, '-v', 'error', '-y', '-i', str(raw), '-af',
                    f'atrim=0:{end:.3f},afade=t=out:st={end - fade:.3f}:d={fade:.3f},apad=pad_dur=0.4',
                    '-c:a', 'pcm_s16le', str(out)], check=True)
    raw.unlink()
    b['duration'] = round(end + 0.4, 3)
    b['file'] = out.name
    (d / f'{sid}.beats.json').write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding='utf-8')
    print(out, 'duration', b['duration'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
