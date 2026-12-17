# SPDX-License-Identifier: Apache-2.0
"""Runs every tool on a small made-up song. ffmpeg and FluidSynth parts are skipped when the program is missing."""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pretty_midi as pm
import pytest
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import clash  # noqa: E402
import glide_synth  # noqa: E402
import sfz_sampler  # noqa: E402

FFMPEG = os.environ.get("FFMPEG") or shutil.which("ffmpeg")


def run(tool, *args, **env):
    r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / tool), *map(str, args)], capture_output=True,
                       text=True, encoding="utf-8", env={**os.environ, **env})
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


@pytest.fixture
def song(tmp_path):
    m = pm.PrettyMIDI(initial_tempo=120)
    for name, notes in (("lead synth", [(72, 0, 1), (74, 1, 2), (76, 2, 2.4)]), ("pad", [(71, 0, 1), (60, 1, 2)]),
                        ("synth bass", [(36, 0, 0.4), (38, 1, 1.4)])):
        i = pm.Instrument(program=0, name=name)
        i.notes = [pm.Note(100, p, a, b) for p, a, b in notes]
        m.instruments.append(i)
    m.write(str(tmp_path / "s.mid"))
    (tmp_path / "s.beats.json").write_text(json.dumps({"bpm_nominal": 120, "beats": [k * 0.5 for k in range(8)]}))
    return tmp_path


@pytest.fixture
def wav(tmp_path):
    sr = 22050
    t = np.arange(sr * 14) / sr
    y = 0.3 * np.sin(2 * np.pi * 220 * t) * np.where((t > 5) & (t < 8), 0.05, 1)
    y += 0.5 * np.sin(2 * np.pi * 60 * t) * np.exp(-(t % 0.5) * 12) * ((t < 5) | (t > 8))
    sf.write(str(tmp_path / "w.wav"), np.stack([y, y * 0.9], axis=1), sr)
    return tmp_path / "w.wav"


def test_clash_is_found_and_fixed(song):
    assert len(clash.find(pm.PrettyMIDI(str(song / "s.mid")), 120)) == 1
    run("clash.py", "fix", song, "s", song / "out")
    rep = json.loads((song / "out" / "s.clash_fix.json").read_text(encoding="utf-8"))
    assert (rep["before"], rep["after"]) == (1, 0)


def test_humanize_is_repeatable_and_leaves_bass_starts(song):
    run("humanize.py", song, "s")
    a = (song / "live" / "s.mid").read_bytes()
    run("humanize.py", song, "s")
    assert a == (song / "live" / "s.mid").read_bytes()
    bass = [i for i in pm.PrettyMIDI(str(song / "live" / "s.mid")).instruments if i.name == "synth bass"][0]
    assert [round(n.start, 2) for n in bass.notes] == [0, 1]
    run("humanize.py", song, "s", "--yoin")
    assert (song / "yoin" / "s.mid").exists()


def test_glide_synth_writes_sound_at_the_right_pitch(song):
    run("glide_synth.py", song, "s", "lead synth", song / "o")
    y, sr = sf.read(str(song / "o" / "tracks" / "lead synth.wav"))
    assert sr == glide_synth.SR and abs(np.abs(y).max() - 0.5) < 0.01
    seg = y[int(0.5 * sr):int(0.9 * sr)].mean(axis=1)
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    f = np.fft.rfftfreq(len(seg), 1 / sr)
    band = (f > 400) & (f < 700)
    assert abs(f[band][spec[band].argmax()] - 523.25) < 8


def test_sfz_sampler_shifts_pitch(song):
    t = np.arange(48000) / 48000
    sf.write(str(song / "a 1.wav"), 0.5 * np.sin(2 * np.pi * 440 * t), 48000)
    (song / "i.sfz").write_text("<group> ampeg_release=0.1\n<region> sample=a 1.wav lokey=60 hikey=80 pitch_keycenter=a4\n")
    assert sfz_sampler.key_num("a4") == 69
    run("sfz_sampler.py", song, "s", "lead synth", song / "i.sfz", song / "o")
    y, sr = sf.read(str(song / "o" / "tracks" / "lead synth.wav"))
    seg = y[int(0.2 * sr):int(0.8 * sr), 0]
    assert abs(np.abs(np.fft.rfft(seg)).argmax() * sr / len(seg) - 523.25) < 4


def test_song_shape_finds_the_break(wav):
    out = wav.with_suffix(".json")
    run("song_shape.py", wav, 120, out)
    r = json.loads(out.read_text(encoding="utf-8"))
    assert 4 <= r["break_at_s"] <= 8 and r["beats"]


@pytest.mark.skipif(not FFMPEG, reason="needs ffmpeg")
def test_beat_video_and_ears(wav):
    out = wav.with_suffix(".json")
    run("song_shape.py", wav, 120, out)
    run("beat_video.py", "--wav", wav, "--stage", out, "--title", "Test", "--dur", 1, "--size", "320x180", "--out", wav.with_suffix(".mp4"))
    assert wav.with_suffix(".mp4").stat().st_size > 1000
    run("ears.py", wav)
    assert (wav.parent / "ears" / "w.spec.png").exists()
    assert json.loads((wav.parent / "ears" / "w.ears.json").read_text(encoding="utf-8"))["sections"]


@pytest.mark.skipif(not (FFMPEG and os.environ.get("SOUNDFONT")), reason="needs ffmpeg, FluidSynth and SOUNDFONT")
def test_render(song):
    run("render.py", song, "s")
    y, sr = sf.read(str(song / "s_draft.wav"))
    assert sr == 48000 and np.abs(y).max() > 0.01
