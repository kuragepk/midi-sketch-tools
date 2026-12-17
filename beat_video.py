# SPDX-License-Identifier: Apache-2.0
"""A music video without a video model: the song's own beats, sections and words drive the picture.

  python beat_video.py --wav SONG.wav --stage STAGE.json
      [--asr WHISPER.json] [--cover COVER.png] [--title TEXT] [--palette neon|dusk|festival] --out OUT.mp4

Layers (bottom to top):
  1. background: the cover image with a slow zoom (ffmpeg zoompan), or a moving gradient drawn here
  2. a layer drawn here per frame (RGBA, piped to ffmpeg): spectrum bars coloured by section, a flash on each
     beat (stronger in the drop), a dark veil in the break, a thin progress line
  3. words: the recogniser's timed lines as subtitles (ASS, rendered by ffmpeg's libass), and the title at the start
STAGE.json comes from song_shape.py. WHISPER.json is the JSON of whisper.cpp (-oj).
The sound is the song itself, untouched. Output H.264 + AAC, 1280x720, 30 fps.
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys

import librosa
import numpy as np

W, H, FPS = 1280, 720, 30
FFMPEG = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"
BARS = 48
PALETTES = {
    "neon": {"body": (40, 220, 255), "build": (255, 220, 60), "drop": (255, 60, 200), "break": (90, 110, 255),
             "bg": ((10, 0, 40), (0, 30, 60))},
    "dusk": {"body": (255, 170, 90), "build": (255, 230, 140), "drop": (255, 90, 90), "break": (140, 120, 200),
             "bg": ((30, 10, 30), (60, 20, 10))},
    "festival": {"body": (255, 200, 80), "build": (255, 255, 160), "drop": (255, 80, 40), "break": (120, 200, 255),
                 "bg": ((20, 5, 0), (50, 10, 20))},
}


def ass_time(t: float) -> str:
    h, rem = divmod(max(0.0, t), 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def to_seconds(stamp: str) -> float:
    h, m, rest = stamp.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def write_ass(path: pathlib.Path, asr: str | None, title: str, offset: float = 0.0, length: float = 1e9) -> None:
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
        "Style: Lyric,Yu Gothic UI,40,&H00FFFFFF,&H00FFFFFF,&H00301030,&H80000000,1,0,0,0,100,100,1,0,1,3,1,8,60,60,70,1",
        "Style: Title,Yu Gothic UI,64,&H00FFFFFF,&H00FFFFFF,&H00200820,&H80000000,1,0,0,0,100,100,4,0,1,4,2,5,60,60,0,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    if title:
        lines.append(f"Dialogue: 1,{ass_time(0.3)},{ass_time(3.8)},Title,,0,0,0,,{{\\fad(400,600)}}{title}")
    if asr:
        data = json.loads(pathlib.Path(asr).read_text(encoding="utf-8"))
        for seg in data.get("transcription", []):
            text = seg.get("text", "").strip().replace("♪", "").strip()
            if not text or text.startswith("(") or text.startswith("[") or not any(ch.isalnum() for ch in text):
                continue  # whisper's own labels and lone marks such as "~" are not words
            a, z = to_seconds(seg["timestamps"]["from"]) - offset, to_seconds(seg["timestamps"]["to"]) - offset
            if z <= 0 or a >= length:
                continue
            a, z = max(0.0, a), min(length, z)
            lines.append(f"Dialogue: 0,{ass_time(a)},{ass_time(z)},Lyric,,0,0,0,,{{\\fad(200,200)}}{text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def spectrum(y: np.ndarray, sr: int, n_frames: int) -> np.ndarray:
    hop = int(round(sr / FPS))
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=hop, n_mels=BARS, fmax=12000)
    db = librosa.power_to_db(mel, ref=np.max)
    level = np.clip((db + 70) / 70, 0, 1).T  # frames x bars
    for k in range(1, len(level)):  # bars rise at once and fall slowly, so they read as motion, not flicker
        level[k] = np.maximum(level[k], level[k - 1] * 0.86)
    if len(level) < n_frames:
        level = np.vstack([level, np.zeros((n_frames - len(level), BARS))])
    return level[:n_frames]


def beat_curves(stage: dict, n_frames: int) -> tuple[np.ndarray, list[str], np.ndarray]:
    flash = np.zeros(n_frames)
    section = ["body"] * n_frames
    intensity = np.zeros(n_frames)
    beats = stage["beats"]
    for k, b in enumerate(beats):
        f0 = int(b["t"] * FPS)
        f1 = int(beats[k + 1]["t"] * FPS) if k + 1 < len(beats) else n_frames
        for f in range(max(0, f0), min(n_frames, f1)):
            section[f] = b["section"]
            intensity[f] = b["intensity"]
            age = (f - f0) / FPS
            strength = 1.0 if b["section"] == "drop" else 0.55 if b["section"] == "build" else 0.35
            flash[f] = strength * np.exp(-age * 9)
    return flash, section, intensity


def gradient(t: float, colours) -> np.ndarray:
    a, b = np.array(colours[0], float), np.array(colours[1], float)
    yy = np.linspace(0, 1, H)[:, None]
    xx = np.linspace(0, 1, W)[None, :]
    mix = (0.5 + 0.5 * np.sin(2 * np.pi * (xx * 0.6 + yy * 0.4 + t * 0.03)))[..., None]
    return a * (1 - mix) + b * mix


def draw(frame_i: int, level: np.ndarray, flash: float, sec: str, inten: float, pal: dict, total: int,
         solid_bg: bool) -> bytes:
    t = frame_i / FPS
    rgba = np.zeros((H, W, 4), np.float32)
    if solid_bg:
        rgba[..., :3] = gradient(t, pal["bg"])
        rgba[..., 3] = 255
    colour = np.array(pal.get(sec, pal["body"]), np.float32)
    # beat flash: a soft light from the centre
    if flash > 0.01:
        yy, xx = np.ogrid[:H, :W]
        r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
        glow = np.clip(1 - r, 0, 1)[..., None] * flash * 140
        rgba[..., :3] = rgba[..., :3] + glow * colour / 255
        rgba[..., 3] = np.maximum(rgba[..., 3], glow[..., 0] * 1.6)
        if sec == "drop":
            # in the drop each beat also sends out a ring, so the drop reads as a pulse and not only a brighter light
            age = -np.log(max(flash, 1e-6)) / 9
            radius = 0.12 + age * 2.4
            ring = np.clip(1 - np.abs(r - radius) / 0.025, 0, 1)[..., None] * flash * 255
            rgba[..., :3] = np.maximum(rgba[..., :3], ring * colour / 255)
            rgba[..., 3] = np.maximum(rgba[..., 3], ring[..., 0])
    # break: a dark veil so the drop that follows feels brighter
    if sec == "break":
        rgba[..., :3] *= 0.6
        rgba[..., 3] = np.maximum(rgba[..., 3], 90)
    # spectrum bars along the bottom, mirrored
    bar_w = W / BARS
    base = H - 40
    gain = 0.5 + 0.8 * inten + (0.4 if sec == "drop" else 0)
    for i in range(BARS):
        h = int(level[i] * 150 * gain)
        if h <= 0:
            continue
        x0, x1 = int(i * bar_w + 2), int((i + 1) * bar_w - 2)
        rgba[base - h:base, x0:x1, :3] = colour
        rgba[base - h:base, x0:x1, 3] = 150
        rgba[base:base + h // 4, x0:x1, :3] = colour * 0.5
        rgba[base:base + h // 4, x0:x1, 3] = 60
    # progress line
    x = int(W * frame_i / max(1, total - 1))
    rgba[H - 6:H - 3, :x, :3] = colour
    rgba[H - 6:H - 3, :x, 3] = 200
    return np.clip(rgba, 0, 255).astype(np.uint8).tobytes()


def main(argv: list[str]) -> int:
    global W, H
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--asr")
    ap.add_argument("--cover")
    ap.add_argument("--title", default="")
    ap.add_argument("--palette", default="neon", choices=sorted(PALETTES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default=f"{W}x{H}", help="e.g. 720x1280 for a phone-sized short")
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the song where the clip starts")
    ap.add_argument("--dur", type=float, default=0.0, help="clip length in seconds (0 = to the end)")
    a = ap.parse_args(argv)
    W, H = (int(v) for v in a.size.lower().split("x"))
    if a.title.startswith("@"):  # a UTF-8 file, so a Japanese title never goes through the shell
        a.title = pathlib.Path(a.title[1:]).read_text(encoding="utf-8").strip()
    out = pathlib.Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    y, sr = librosa.load(a.wav, sr=22050, mono=True)
    n_frames = int(len(y) / sr * FPS)
    stage = json.loads(pathlib.Path(a.stage).read_text(encoding="utf-8"))
    level = spectrum(y, sr, n_frames)
    flash, section, intensity = beat_curves(stage, n_frames)
    f_start = int(a.start * FPS)
    n_clip = min(n_frames - f_start, int(a.dur * FPS)) if a.dur else n_frames - f_start
    ass = out.with_suffix(".ass")
    write_ass(ass, a.asr, a.title, a.start, n_clip / FPS)
    pal = PALETTES[a.palette]
    if a.cover:
        bg = ["-loop", "1", "-framerate", str(FPS), "-i", str(pathlib.Path(a.cover).resolve())]
        bg_filter = (f"[0:v]scale={W * 2}:{H * 2}:force_original_aspect_ratio=increase,crop={W * 2}:{H * 2},"
                     f"zoompan=z='min(1+0.0004*on,1.35)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS},"
                     f"eq=brightness=-0.08[bg]")
    else:
        bg = ["-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:r={FPS}"]
        bg_filter = "[0:v]null[bg]"
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *bg,
           "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-ss", f"{a.start:.3f}", "-t", f"{n_clip / FPS:.3f}", "-i", str(pathlib.Path(a.wav).resolve()),
           "-filter_complex", f"{bg_filter};[bg][1:v]overlay=format=auto:shortest=1,subtitles={ass.name}[v]",
           "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-shortest", "-frames:v", str(n_clip), out.name]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, cwd=str(out.parent))
    try:
        for k in range(n_clip):
            f = f_start + k
            p.stdin.write(draw(k, level[f], flash[f], section[f], intensity[f], pal, n_clip, not a.cover))
    finally:
        p.stdin.close()
    code = p.wait()
    print(f"beat_video: {out} ({n_clip} frames, {W}x{H}) exit {code}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
