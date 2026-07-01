#!/usr/bin/env python3
"""Сборка эпизода в режиме «субтитры поверх готового фонового видео».

⚠ ОТДЕЛЬНЫЙ режим — НЕ трогает Ken-Burns-сборку (build_localized_video.py).
Введён под эпизод 129: вместо покадрового видеоряда из картинок берётся
готовое фоновое видео `fon.mp4` (уже со своим звуком), поверх которого
кладётся отдельная дорожка озвучки и прожигаются субтитры.

Что делает:
  1. concat частей озвучки `input/<lang>/*.mp4` → work/timings/audio_<lang>_full.wav
     (если ещё нет — переиспользуется готовый).
  2. MMS-выравнивание текста по озвучке — вызывает СУЩЕСТВУЮЩИЙ
     force_align_mms_fullaudio_v2.py (с большим --encoder-chunk-sec, чтобы
     убрать артефакт стыков 60-сек чанков). Метрика coverage проверяется
     против --min-coverage.
  3. SRT из alignment_<lang>.json — переиспользует generate_srt_cues/render_srt
     из build_localized_video.py (тот же алгоритм/стиль, что у всех эпизодов).
  4. Финальный рендер:
     - видео: fon.mp4 обрезается до конца озвучки + затухание (--fade сек),
       поверх прожигаются субтитры;
     - звук: фон (со своим звуком, опц. деликатный денойз шипения) + озвучка,
       микс amix=normalize=0 (озвучка НЕ теряет громкость), затухание в конце;
     - озвучка не деградирует: промежуточный микс в PCM, финал — AAC высокого
       битрейта (>> исходных 123k).

CLI:
  python build_129_bg_subs.py --episode 129 --lang ro --project skazki
        [--fade 2.0] [--denoise strong|soft|none] [--min-coverage 99.5]
        [--encoder-chunk-sec 300] [--cq 19] [--audio-bitrate 256k]
        [--skip-align] [--no-subtitles] [--fon PATH] [--output PATH]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(r"E:\video-decompose")
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
PYTHON = sys.executable

# Переиспользуем генерацию SRT из основного билдера (тот же стиль субтитров).
sys.path.insert(0, str(SCRIPTS_DIR / "phase5_build"))
from build_localized_video import generate_srt_cues, render_srt  # noqa: E402

# Стиль субтитров — 1-в-1 как в build_localized_video.py (все эпизоды одинаковы).
SUB_STYLE = (
    "FontName=Inter,FontSize=22,"
    "PrimaryColour=&H00FFFFFF&,"
    "OutlineColour=&H00000000&,"
    "BorderStyle=1,Outline=1.3,Shadow=0,"
    "Alignment=2,MarginV=40"
)

# Профили денойза дорожки фона (afftdn). tn=1 — адаптивное отслеживание шума.
DENOISE = {
    "strong": "afftdn=nr=20:nf=-35:tn=1",
    "soft": "afftdn=nr=12:nf=-40:tn=1",
}

# Расширения аудио-частей озвучки (RU 129 пришёл в .MP3, остальные — .mp4).
AUDIO_EXTS = (".mp4", ".mp3", ".m4a", ".wav", ".aac", ".flac")


def _collapse_dash_dups(doc: dict) -> tuple[dict, int]:
    """Схлопнуть подряд идущие ОДИНАКОВЫЕ слова с дефисом.

    MMS-нормализация бьёт дефисные токены (s-au → s+au), и КАЖДАЯ часть
    сохраняет исходный orig ("s-au") → в SRT слово дублируется ("s-au s-au").
    Реальный румынский текст не повторяет "s-au s-au"/"demult-demult …" подряд,
    поэтому схлопывание подряд идентичных дефисных слов точно убирает только
    артефакт, не трогая настоящий текст. Интервал расширяем (start первого,
    end последнего)."""
    n = 0
    for seg in doc.get("segments") or []:
        ws = seg.get("words") or []
        out: list[dict] = []
        for w in ws:
            word = (w.get("word") or "")
            if out and "-" in word and out[-1].get("word") == word:
                out[-1]["end"] = w["end"]
                out[-1]["score"] = max(out[-1].get("score", 0), w.get("score", 0))
                n += 1
            else:
                out.append(dict(w))
        seg["words"] = out
    return doc, n


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _run(cmd: list[str], timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def _probe_duration(p: Path) -> float:
    r = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
              "-of", "default=noprint_wrappers=1:nokey=1", str(p)])
    return float(r.stdout.strip())


def _probe_sr(p: Path) -> int:
    r = _run(["ffprobe", "-v", "error", "-select_streams", "a:0",
              "-show_entries", "stream=sample_rate",
              "-of", "default=noprint_wrappers=1:nokey=1", str(p)])
    return int(r.stdout.strip())


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--project", default="skazki")
    ap.add_argument("--fade", type=float, default=2.0,
                    help="затухание видео+звука после конца озвучки, сек")
    ap.add_argument("--denoise", choices=["strong", "soft", "none"], default="strong",
                    help="деликатное удаление шипения с дорожки фона")
    ap.add_argument("--min-coverage", type=float, default=99.5)
    ap.add_argument("--encoder-chunk-sec", type=float, default=300.0,
                    help="размер чанка энкодера MMS (большой = меньше стыков → выше score)")
    ap.add_argument("--cq", type=int, default=19, help="NVENC качество видео (меньше=лучше)")
    ap.add_argument("--audio-bitrate", default="256k")
    ap.add_argument("--skip-align", action="store_true")
    ap.add_argument("--skip-mix", action="store_true",
                    help="переиспользовать готовый mix_<lang>.wav (не микшировать заново)")
    ap.add_argument("--no-subtitles", action="store_true")
    ap.add_argument("--fon", default="", help="путь к фоновому видео (по умолч. авто)")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    lang = args.lang.lower()
    ep_dir = PROJECT_ROOT / args.project / args.episode
    inbox = ep_dir / "input" / lang
    timings_dir = ep_dir / "work" / "timings"
    timings_dir.mkdir(parents=True, exist_ok=True)
    out_root = ep_dir / "output" / lang
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = ep_dir / "work" / "_bg_build"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    wav_path = timings_dir / f"audio_{lang}_full.wav"
    align_path = timings_dir / f"alignment_{lang}.json"

    # --- фоновое видео ---
    if args.fon:
        fon = Path(args.fon)
    else:
        cand = [ep_dir / "input" / "fon.mp4", ep_dir / "fon.mp4", inbox / "fon.mp4"]
        fon = next((c for c in cand if c.exists()), None)
    if not fon or not fon.exists():
        print(f"ERROR: фоновое видео не найдено (искал {ep_dir/'input'/'fon.mp4'})", file=sys.stderr)
        return 1
    _log(f"фон: {fon}")

    # --- озвучка (части любого аудио-формата, сортировка по имени) ---
    voice_parts = sorted(p for p in inbox.iterdir()
                         if p.suffix.lower() in AUDIO_EXTS and p.stem.lower() != f"audio_{lang}_full")
    if not voice_parts:
        print(f"ERROR: нет частей озвучки {AUDIO_EXTS} в {inbox}", file=sys.stderr)
        return 1
    _log(f"озвучка: {len(voice_parts)} частей — {[p.name for p in voice_parts]}")
    # Целевой sample_rate = sr озвучки (чтобы НЕ ресемплить её → не терять качество).
    # RU-озвучка 44100 + фон 44100 → финал 44100 вообще без ресемпла.
    target_sr = _probe_sr(voice_parts[0])
    _log(f"целевой sample_rate = {target_sr} Hz (из озвучки; ресемпла озвучки нет)")

    # ============== 1. concat озвучки → wav (для MMS и для микса) ==============
    if not wav_path.exists():
        _log(f"concat озвучки → audio_full.wav ({target_sr} stereo PCM)")
        inputs = []
        for p in voice_parts:
            inputs += ["-i", str(p)]
        fc = "".join(f"[{i}:a]" for i in range(len(voice_parts))) + \
             f"concat=n={len(voice_parts)}:v=0:a=1[a]"
        r = _run(["ffmpeg", "-hide_banner", "-y", *inputs,
                  "-filter_complex", fc, "-map", "[a]",
                  "-ar", str(target_sr), "-ac", "2", "-c:a", "pcm_s16le", str(wav_path)])
        if r.returncode != 0:
            print(f"ERROR concat: {r.stderr[-500:]}", file=sys.stderr)
            return 1
    d_voice = _probe_duration(wav_path)
    d_final = d_voice + args.fade
    _log(f"D_voice={d_voice:.2f}s  fade={args.fade}s  →  D_final={d_final:.2f}s")

    # ============== 2. Выравнивание ==============
    # RU — кириллицу MMS не умеет (латинизирует в a-z), идём через wav2vec2-RU
    # (отдельный align_ru_known_text.py). Остальные языки — MMS full-audio.
    if not args.skip_align:
        if lang == "ru":
            _log("RU-выравнивание (whisperx wav2vec2-RU по известному тексту)...")
            r = subprocess.run(
                [PYTHON, str(SCRIPTS_DIR / "_orchestrator" / "align_ru_known_text.py"),
                 "--episode", args.episode, "--project", args.project,
                 "--min-coverage", str(args.min_coverage)],
                encoding="utf-8", errors="replace")
        else:
            _log(f"MMS-выравнивание (encoder-chunk={args.encoder_chunk_sec}s)...")
            r = subprocess.run(
                [PYTHON, str(SCRIPTS_DIR / "phase4_alignment" / "force_align_mms_fullaudio_v2.py"),
                 "--episode", args.episode, "--lang", lang, "--project", args.project,
                 "--encoder-chunk-sec", str(args.encoder_chunk_sec)],
                encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print(f"ERROR: выравнивание упало (code {r.returncode})", file=sys.stderr)
            return 1
    if not align_path.exists():
        print(f"ERROR: {align_path} не найден", file=sys.stderr)
        return 1
    align_doc = json.loads(align_path.read_text(encoding="utf-8"))
    cov = float(align_doc.get("alignment_coverage_pct", 0))
    _log(f"align coverage = {cov}%  (порог {args.min_coverage}%)")
    if cov < args.min_coverage:
        print(f"ERROR: coverage {cov}% < порога {args.min_coverage}%", file=sys.stderr)
        return 2

    # ============== 3. SRT ==============
    srt_path = out_root / f"{lang}_subtitles.srt"
    cues = []
    if not args.no_subtitles:
        align_doc, n_dups = _collapse_dash_dups(align_doc)
        if n_dups:
            _log(f"схлопнуто дефисных дублей (s-au s-au → s-au): {n_dups}")
        cues = generate_srt_cues(align_doc)
        srt_path.write_text(render_srt(cues), encoding="utf-8")
        _log(f"SRT: {len(cues)} реплик → {srt_path.name}")

    # ============== 4а. микс аудио → temp PCM ==============
    # Фон: обрезка до D_final → денойз шипения → ресемпл 48000.
    # Озвучка: ресемпл 48000. amix normalize=0 (озвучка не теряет громкость).
    # afade в конце — синхронно с видео-затуханием.
    mix_wav = tmp_dir / f"mix_{lang}.wav"
    bg_chain = [f"atrim=0:{d_final:.3f}", "asetpts=N/SR/TB"]
    if args.denoise != "none":
        bg_chain.append(DENOISE[args.denoise])
    bg_chain.append(f"aresample={target_sr}")
    fc_audio = (
        f"[0:a]{','.join(bg_chain)}[bg];"
        f"[1:a]aresample={target_sr}[vo];"
        f"[bg][vo]amix=inputs=2:normalize=0:duration=longest:dropout_transition=0[mx];"
        f"[mx]afade=t=out:st={d_voice:.3f}:d={args.fade}[a]"
    )
    if args.skip_mix and mix_wav.exists():
        _log(f"микс аудио: переиспользую готовый {mix_wav.name}")
    else:
        _log(f"микс аудио (денойз={args.denoise}) → {mix_wav.name}")
        r = _run(["ffmpeg", "-hide_banner", "-y", "-i", str(fon), "-i", str(wav_path),
                  "-filter_complex", fc_audio, "-map", "[a]",
                  "-c:a", "pcm_s16le", "-ar", str(target_sr), "-ac", "2", str(mix_wav)], timeout=1800)
        if r.returncode != 0:
            print(f"ERROR микс: {r.stderr[-800:]}", file=sys.stderr)
            return 3

    # ============== 4б. видео: обрезка + затухание + прожиг субтитров + mux ==============
    out_path = Path(args.output) if args.output else out_root / f"{args.episode}_{lang}_v2.mp4"
    srt_esc = str(srt_path).replace("\\", "/").replace(":", "\\:")
    vf_parts = [f"fade=t=out:st={d_voice:.3f}:d={args.fade}"]
    if not args.no_subtitles and cues:
        vf_parts.append(f"subtitles='{srt_esc}':force_style='{SUB_STYLE}'")
    vf = ",".join(vf_parts)

    def _enc(vf_str: str) -> subprocess.CompletedProcess:
        return _run([
            "ffmpeg", "-hide_banner", "-y", "-loglevel", "error",
            "-i", str(fon), "-i", str(mix_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", vf_str, "-t", f"{d_final:.3f}", "-r", "30",
            "-c:v", "h264_nvenc", "-preset", "p4", "-cq", str(args.cq),
            "-profile:v", "high", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", args.audio_bitrate, "-ar", str(target_sr), "-ac", "2",
            "-movflags", "+faststart", str(out_path),
        ], timeout=3600)

    _log(f"рендер видео (NVENC cq{args.cq}, прожиг субтитров) → {out_path.name}")
    proc = _enc(vf)
    if proc.returncode != 0 and "Inter" in vf:
        _log("WARN: burn упал — пробую шрифт Arial")
        proc = _enc(vf.replace("FontName=Inter", "FontName=Arial"))
    if proc.returncode != 0:
        print(f"ERROR рендер: {proc.stderr[-800:]}", file=sys.stderr)
        return 4

    # ============== 5. верификация ==============
    d_out = _probe_duration(out_path)
    r = _run(["ffprobe", "-v", "error", "-select_streams", "a:0",
              "-show_entries", "stream=sample_rate,channels,bit_rate,codec_name",
              "-of", "default=noprint_wrappers=1", str(out_path)])
    size_mb = out_path.stat().st_size // (1024 * 1024)
    print()
    print("=" * 60)
    print(f"  СБОРКА {lang.upper()} (фон+субтитры) ГОТОВА")
    print("=" * 60)
    print(f"  файл:      {out_path}")
    print(f"  размер:    {size_mb} MB")
    print(f"  длит-сть:  {d_out:.2f}s (ожид {d_final:.2f}s, Δ{abs(d_out-d_final)*1000:.0f}ms)")
    print(f"  align cov: {cov}%")
    print(f"  субтитры:  {len(cues)} реплик, денойз фона: {args.denoise}")
    for line in r.stdout.strip().splitlines():
        print(f"  audio {line}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
