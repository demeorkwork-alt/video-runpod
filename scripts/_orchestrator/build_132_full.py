#!/usr/bin/env python3
"""Финальная сборка эпизода 132 (история для сна) — голос с t=0.

⚠ ОТДЕЛЬНЫЙ режим (132). Структура:
  ВИДЕО: [вступление work/intro_<lang>.mp4] --кроссфейд--> [основа: фоновое видео
         (для RU = 01.mp4) зациклено БЕСШОВНО (boomerang) до конца + тёплый фильтр].
  ЗВУК:  озвучка (голос, с t=0) + фоновый звук из фон-видео (денойз + тише голоса),
         зациклен на всю длину; в конце общее затухание.
  СУБТИТРЫ: прожиг по alignment_<lang>.json, с начала.
  Длина = длительность озвучки + --fade.

Переиспользует generate_srt_cues/render_srt из build_localized_video (единый стиль).

CLI:
  python build_132_full.py --lang ru --fon 01.mp4 [--bg-gain -18] [--denoise strong]
       [--fade 2.0] [--xfade 1.5] [--cq 20]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(r"E:\video-decompose")
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
EP_DIR = PROJECT_ROOT / "skazki" / "132"

sys.path.insert(0, str(SCRIPTS_DIR / "phase5_build"))
from build_localized_video import generate_srt_cues, render_srt  # noqa: E402

# тот же стиль субтитров и тёплый фильтр, что и во вступлении
sys.path.insert(0, str(SCRIPTS_DIR / "_orchestrator"))
from build_132_intro import WARM  # noqa: E402

SUB_STYLE = ("FontName=Inter,FontSize=22,PrimaryColour=&H00FFFFFF&,"
             "OutlineColour=&H00000000&,BorderStyle=1,Outline=1.3,Shadow=0,"
             "Alignment=2,MarginV=40")
# light — для естественного фона (костёр/река): срезает лишь лёгкий шум, не трогая
# широкополосный звук костра/реки (strong его «съедает», т.к. он шумоподобен).
DENOISE = {"strong": "afftdn=nr=20:nf=-35:tn=1", "soft": "afftdn=nr=12:nf=-40:tn=1",
           "light": "afftdn=nr=6:nf=-25:tn=1"}
W, H, FPS = 1920, 1080, 30


def _run(cmd, timeout=None):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def _dur(p: Path) -> float:
    r = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
              "-of", "default=noprint_wrappers=1:nokey=1", str(p)])
    return float(r.stdout.strip())


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="ru")
    ap.add_argument("--fon", required=True, help="имя фон-видео в input/ (напр. 01.mp4)")
    ap.add_argument("--bg-gain", type=float, default=-18.0, help="приглушение фона, дБ (тише голоса)")
    ap.add_argument("--denoise", choices=["strong", "soft", "light", "none"], default="light")
    ap.add_argument("--skip-video", action="store_true",
                    help="переиспользовать готовые unit.mp4 + video_noaudio.mp4 (пересобрать только звук+субтитры)")
    ap.add_argument("--fade", type=float, default=2.0, help="затухание в конце, сек")
    ap.add_argument("--xfade", type=float, default=1.5, help="кроссфейд вступление→основа, сек")
    ap.add_argument("--cq", type=int, default=20)
    ap.add_argument("--audio-bitrate", default="256k")
    args = ap.parse_args()

    lang = args.lang.lower()
    inbox = EP_DIR / "input" / lang
    timings = EP_DIR / "work" / "timings"
    tmp = EP_DIR / "work" / "_132_build"
    tmp.mkdir(parents=True, exist_ok=True)
    out_root = EP_DIR / "output" / lang
    out_root.mkdir(parents=True, exist_ok=True)

    fon = EP_DIR / "input" / args.fon
    intro = EP_DIR / "work" / f"intro_{lang}.mp4"
    voice_wav = timings / f"audio_{lang}_full.wav"
    align_path = timings / f"alignment_{lang}.json"
    for p in (fon, intro, voice_wav, align_path):
        if not p.exists():
            print(f"ERROR: нет {p}", file=sys.stderr)
            return 1

    d_voice = _dur(voice_wav)
    d_final = d_voice + args.fade
    intro_dur = _dur(intro)
    base_len = d_final - intro_dur + args.xfade   # основа покрывает стык-кроссфейд
    sr = int(_run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                   "-show_entries", "stream=sample_rate", "-of",
                   "default=noprint_wrappers=1:nokey=1", str(voice_wav)]).stdout.strip())
    print(f"озвучка={d_voice:.1f}s intro={intro_dur:.1f}s → финал={d_final:.1f}s, основа={base_len:.1f}s, sr={sr}", flush=True)

    # ---- SRT ----
    align_doc = json.loads(align_path.read_text(encoding="utf-8"))
    cues = generate_srt_cues(align_doc)
    srt_path = out_root / f"{lang}_subtitles.srt"
    srt_path.write_text(render_srt(cues), encoding="utf-8")
    print(f"SRT: {len(cues)} реплик", flush=True)

    # ---- 1-3. ВИДЕОРЯД (boomerang-unit → основа+фильтр → склейка с вступлением) ----
    unit = tmp / "unit.mp4"
    base_v = tmp / "base_v.mp4"
    video_ns = tmp / "video_noaudio.mp4"
    if args.skip_video and unit.exists() and video_ns.exists():
        print("[1-3/5] переиспользую готовые unit.mp4 + video_noaudio.mp4 (--skip-video)", flush=True)
    else:
        print("[1/5] boomerang-unit фона (бесшовный)...", flush=True)
        fc_unit = ("[0:v]scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d,fps=%d,"
                   "setsar=1,format=yuv420p,split[va][vb];[vb]reverse[vr];[va][vr]concat=n=2:v=1:a=0[v];"
                   "[0:a]asplit[aa][ab];[ab]areverse[ar];[aa][ar]concat=n=2:v=0:a=1[a]" % (W, H, W, H, FPS))
        r = _run(["ffmpeg", "-hide_banner", "-y", "-i", str(fon), "-filter_complex", fc_unit,
                  "-map", "[v]", "-map", "[a]", "-c:v", "h264_nvenc", "-preset", "p5", "-cq", "20",
                  "-c:a", "pcm_s16le", str(unit)], timeout=900)
        if r.returncode != 0:
            print(f"ERROR unit: {r.stderr[-700:]}", file=sys.stderr)
            return 2
        n_loop = int(base_len / _dur(unit)) + 2
        print(f"[2/5] основа-видео (loop×{n_loop} + тёплый фильтр)...", flush=True)
        r = _run(["ffmpeg", "-hide_banner", "-y", "-stream_loop", str(n_loop), "-i", str(unit),
                  "-t", f"{base_len:.3f}", "-an", "-vf", f"{WARM},fps={FPS}",
                  "-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(args.cq),
                  "-pix_fmt", "yuv420p", str(base_v)], timeout=3600)
        if r.returncode != 0:
            print(f"ERROR base_v: {r.stderr[-700:]}", file=sys.stderr)
            return 3
        print("[3/5] склейка вступление→основа (кроссфейд)...", flush=True)
        off = intro_dur - args.xfade
        r = _run(["ffmpeg", "-hide_banner", "-y", "-i", str(intro), "-i", str(base_v),
                  "-filter_complex",
                  f"[0:v]fps={FPS},format=yuv420p[i];[1:v]fps={FPS},format=yuv420p[b];"
                  f"[i][b]xfade=transition=fade:duration={args.xfade}:offset={off:.3f}[v]",
                  "-map", "[v]", "-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(args.cq),
                  "-pix_fmt", "yuv420p", "-r", str(FPS), str(video_ns)], timeout=2400)
        if r.returncode != 0:
            print(f"ERROR video xfade: {r.stderr[-700:]}", file=sys.stderr)
            return 4
    unit_dur = _dur(unit)

    # ---- 4. аудио: фон (loop unit → денойз → приглушить) + озвучка, микс, fade ----
    mix = tmp / "mix.wav"
    print(f"[4/5] аудио-микс (фон денойз={args.denoise}, {args.bg_gain}дБ + голос)...", flush=True)
    bg_chain = [f"aresample={sr}"]
    if args.denoise != "none":
        bg_chain.append(DENOISE[args.denoise])
    bg_chain += [f"volume={args.bg_gain}dB", f"atrim=0:{d_final:.3f}", "asetpts=N/SR/TB"]
    fc_audio = (f"[0:a]{','.join(bg_chain)}[bg];"
                f"[1:a]aresample={sr}[vo];"
                f"[bg][vo]amix=inputs=2:normalize=0:duration=longest:dropout_transition=0[mx];"
                f"[mx]alimiter=limit=0.97,afade=t=out:st={d_voice:.3f}:d={args.fade}[a]")
    r = _run(["ffmpeg", "-hide_banner", "-y", "-stream_loop", str(int(d_final / unit_dur) + 2),
              "-i", str(unit), "-i", str(voice_wav), "-filter_complex", fc_audio,
              "-map", "[a]", "-c:a", "pcm_s16le", "-ar", str(sr), "-ac", "2", str(mix)], timeout=1800)
    if r.returncode != 0:
        print(f"ERROR audio: {r.stderr[-700:]}", file=sys.stderr)
        return 5

    # ---- 5. финал: прожиг субтитров + мукс ----
    out_path = out_root / f"132_{lang}_v2.mp4"
    srt_esc = str(srt_path).replace("\\", "/").replace(":", "\\:")
    print("[5/5] прожиг субтитров + мукс (NVENC)...", flush=True)

    def _enc(font: str):
        vf = f"subtitles='{srt_esc}':force_style='{SUB_STYLE.replace('Inter', font)}'"
        return _run(["ffmpeg", "-hide_banner", "-y", "-i", str(video_ns), "-i", str(mix),
                     "-map", "0:v:0", "-map", "1:a:0", "-vf", vf, "-t", f"{d_final:.3f}",
                     "-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(args.cq),
                     "-pix_fmt", "yuv420p", "-r", str(FPS),
                     "-c:a", "aac", "-b:a", args.audio_bitrate, "-ar", str(sr), "-ac", "2",
                     "-movflags", "+faststart", str(out_path)], timeout=3600)
    proc = _enc("Inter")
    if proc.returncode != 0:
        proc = _enc("Arial")
    if proc.returncode != 0:
        print(f"ERROR final: {proc.stderr[-800:]}", file=sys.stderr)
        return 6

    d_out = _dur(out_path)
    size_mb = out_path.stat().st_size // (1024 * 1024)
    print()
    print("=" * 60)
    print(f"  СБОРКА 132 {lang.upper()} ГОТОВА")
    print(f"  файл:   {out_path}")
    print(f"  размер: {size_mb} MB | длит: {d_out:.1f}s (ожид {d_final:.1f})")
    print(f"  вступление {intro_dur:.1f}s → основа (фон {args.fon}, тёплый, зацикл)")
    print(f"  субтитры: {len(cues)} | фон денойз={args.denoise} {args.bg_gain}дБ")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
