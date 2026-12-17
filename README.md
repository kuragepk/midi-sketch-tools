# midi-sketch-tools

MIDIの下書きを直したり、鳴らしたり、曲の形を数字で見たりする、Pythonの道具です。どのファイルも単独で使えます。

| ファイル | すること |
|---|---|
| `clash.py` | 半音でぶつかる音を見つけ、伴奏の側を直す |
| `humanize.py` | 音の長さ、強さ、時刻に、人が弾いたような揺れを足す |
| `glide_synth.py` | 音程が滑る単音のシンセで、1トラックを鳴らす |
| `sfz_sampler.py` | 簡単なSFZの音源で、1トラックを鳴らす |
| `render.py` | FluidSynthでMIDIをWAVにする |
| `ears.py` | 音の途切れ、明るさ、広がりなどを測り、スペクトログラムを作る |
| `song_shape.py` | 曲の静かな所と盛り上がる所、拍を書き出す |
| `beat_video.py` | `song_shape.py` の結果から、拍で動く動画を作る |

## 使い方

```
pip install -r requirements.txt
python clash.py find song.mid 120
python song_shape.py song.wav 120 shape.json
python beat_video.py --wav song.wav --stage shape.json --out song.mp4
```

`render.py`、`ears.py`、`beat_video.py` にはffmpegが、`render.py` にはFluidSynthとSoundFontも要ります。

`clash.py fix`、`humanize.py`、`glide_synth.py`、`sfz_sampler.py`、`render.py` は、フォルダと曲の名前を受け取り、`曲名.mid` を読みます。`clash.py fix`、`humanize.py`、`render.py` には、次の形の `曲名.beats.json` も要ります。

```json
{"bpm_nominal": 120, "beats": [0.0, 0.5, 1.0]}
```

## 注意

- `clash.py` と `humanize.py` は、トラックの名前(`pad`、`koto`、`synth bass` など)で扱いを変えます。先頭の表を自分の曲に合わせてください。
- 数字は耳の代わりにはなりません。
- 音源は入っていません。

## ライセンス

Apache License 2.0
