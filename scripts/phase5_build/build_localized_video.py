#!/usr/bin/env python3
"""Универсальный билдер локализованного видео под любой язык.

Использует:
  - семантический тайминг (scene_timings_semantic.json) — точные границы
    сцен через Vecalign+LaBSE bitext alignment
  - per-language клип сцены 1 (001_<lang>.mp4) — длительности подобраны
    под нужный язык
  - WhisperX word-level (alignment_<lang>.json) — для генерации SRT
  - h264_nvenc — GPU-ускорение, x4-x10 быстрее libx264

Контигуальные tile-границы: семантические сцены могут перекрываться или
иметь пробелы (нормально для bitext); для финального видео считаем
границу между сценами как midpoint между end[i] и start[i+1], что даёт
ровно total_audio_duration сумму и нет drift'а.

CLI:
    python build_localized_video.py --episode <ID> --lang <CODE>
                                   [--project <NAME>] [--output <PATH>]
                                   [--no-subtitles]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(r"E:\video-decompose")

TARGET_WIDTH = 1920
TARGET_HEIGHT = 1080
TARGET_FPS = 30
NVENC_PRESET = "p1"  # fastest: ~2x encode speed vs p5, negligible quality drop for archival
NVENC_CQ = 21
NVENC_PROFILE = "high"
AUDIO_BITRATE = "192k"
AUDIO_SAMPLE_RATE = "48000"
AUDIO_CHANNELS = "2"

PARALLEL_SEGMENTS = int(os.environ.get("PARALLEL_SEGMENTS", "12"))  # env-override: при дедлоке nvenc снизить (напр. 4)
FADE_DURATION = 0.3
SCENE_001_TAIL_FADE = 0.3
KB_ZOOM_DELTA = 0.08
KB_PAN_ZOOM = 1.05
KB_OVERSAMPLE = 2  # was 1 — 2 даёт subpixel motion → плавный zoom без дрожания
                   # цена: ~25-40% медленнее Phase 5 (pre-scale 1920→3840)

NVENC_RETRY_DELAYS = (5, 5, 5)
SEGMENT_MIN_DURATION = 0.5    # минимальная видимая длительность тайла
PROGRESS_INTERVAL_SEC = 10
CLUSTER_THRESHOLD_SEC = 0.5    # safety-net: схожие [sem_start..sem_end] = cluster

# SRT параметры.
SRT_MAX_CHARS_PER_LINE = 42
SRT_MAX_LINES = 2
SRT_MAX_WORDS_PER_CUE = 10
SRT_MIN_CUE_DURATION = 1.0
SRT_MAX_CUE_DURATION = 6.0
SRT_NATURAL_BREAK_GAP = 0.6


# ---------------------------------------------------------------------------
# Утилиты
# ---------------------------------------------------------------------------

def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", file=sys.stderr, flush=True)


def _run(cmd: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout,
        encoding="utf-8", errors="replace",
    )


def _ffprobe_duration(path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    proc = _run(cmd, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {proc.stderr.strip()}")
    return float(proc.stdout.strip())


def _ffprobe_video_info(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries",
        "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels",
        "-of", "json",
        str(path),
    ]
    proc = _run(cmd, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def _check_nvenc_available() -> bool:
    proc = _run(["ffmpeg", "-hide_banner", "-encoders"], timeout=30)
    if proc.returncode != 0:
        return False
    return "h264_nvenc" in proc.stdout


def _fmt_mmss(seconds: float) -> str:
    total = int(round(seconds))
    return f"{total // 60}:{total % 60:02d}"


def _fmt_srt_ts(seconds: float) -> str:
    """HH:MM:SS,mmm SRT format."""
    if seconds < 0:
        seconds = 0.0
    td = timedelta(seconds=seconds)
    total_ms = int(round(td.total_seconds() * 1000))
    h = total_ms // 3_600_000
    m = (total_ms % 3_600_000) // 60_000
    s = (total_ms % 60_000) // 1000
    ms = total_ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# Поддерживаемые расширения картинок сцен (приоритет слева направо).
# PNG добавлен для эпизодов, где картинки генерятся в PNG (Nano Banana Pro / Flow),
# чтобы не требовать предварительной конвертации в JPEG. ffmpeg читает png нативно.
IMAGE_EXTS = (".jpeg", ".jpg", ".png")


def _resolve_image(gen_dir: Path, ai: int) -> Path:
    """Путь к картинке сцены по asset_index, принимая .jpeg/.jpg/.png.

    Возвращает первый существующий вариант; если ни одного нет — путь с
    `.jpeg` (чтобы preflight корректно отрапортовал об отсутствии).
    """
    for ext in IMAGE_EXTS:
        p = gen_dir / f"{ai:03d}{ext}"
        if p.exists():
            return p
    return gen_dir / f"{ai:03d}.jpeg"


# ---------------------------------------------------------------------------
# Загрузка тайминга + контигуальный tile'инг
# ---------------------------------------------------------------------------

def load_scenes_for_lang(
    timings_path: Path,
    lang: str,
    scenes_meta_path: Path,
) -> tuple[list[dict[str, Any]], float]:
    """Загрузить семантический тайминг и привязать camera-поля из
    scenes_images_only.json. Возвращает (scenes_list, total_audio_duration).
    """
    doc = json.loads(timings_path.read_text(encoding="utf-8"))
    if lang not in doc["languages"]:
        raise ValueError(
            f"язык {lang} не в timings (доступны: {doc['languages']})"
        )
    total_audio = float(doc["total_durations"][lang])

    meta_doc = json.loads(scenes_meta_path.read_text(encoding="utf-8"))
    camera_by_id = {s["id"]: s.get("camera", "static") for s in meta_doc["scenes"]}
    words_by_id = {
        s["id"]: int(s.get("snippet_words", 1)) for s in meta_doc["scenes"]
    }

    out: list[dict[str, Any]] = []
    for sc in doc["scenes"]:
        sid = sc["scene_id"]
        info = sc["durations"][lang]
        out.append({
            "scene_id": sid,
            "asset_index": int(sid.split("_")[1]),
            "sem_start": float(info["start"]),
            "sem_end": float(info["end"]),
            "sem_duration": float(info["duration"]),
            "camera": camera_by_id.get(sid, "static"),
            "snippet_words": words_by_id.get(sid, 1),
        })
    return out, total_audio


def compute_tile_boundaries(
    scenes: list[dict[str, Any]],
    total_audio: float,
    min_tile_duration: float = SEGMENT_MIN_DURATION,
) -> list[dict[str, Any]]:
    """Из семантических [start, end] вычислить КОНТИГУАЛЬНЫЕ tile-границы.

    Сцены могут перекрываться (vecalign мапит 2 nltk-предложения на один
    WhisperX-сегмент) или иметь пробелы (диктор делает паузу). Для
    финального видео нужны смежные тайлы без перекрытий, иначе видео
    дрифтует.

    Стратегия: граница между i и i+1 = midpoint(end[i], start[i+1]).
    Первая граница = 0, последняя = total_audio. Если midpoint даёт
    тайл короче min_tile_duration — сдвигаем границу так, чтобы тайл был
    минимум min_tile_duration.

    Добавляет к каждой сцене:
      tile_start, tile_end, tile_duration
    """
    n = len(scenes)

    # ФАЗА A (cluster safety-net): найти подряд идущие сцены с
    # идентичными/почти-идентичными [sem_start, sem_end] и разделить
    # общий range пропорционально snippet_words. Это страхует от случаев
    # когда align_scenes_semantic.py не разделил блок (N:1 vecalign).
    cluster_log: list[str] = []
    pre_assigned: dict[int, tuple[float, float]] = {}
    i = 0
    while i < n:
        j = i
        while (
            j + 1 < n
            and abs(scenes[j + 1]["sem_start"] - scenes[i]["sem_start"]) < CLUSTER_THRESHOLD_SEC
            and abs(scenes[j + 1]["sem_end"] - scenes[i]["sem_end"]) < CLUSTER_THRESHOLD_SEC
        ):
            j += 1
        if j > i:
            cluster_start = scenes[i]["sem_start"]
            cluster_end = scenes[i]["sem_end"]
            cluster_dur = max(cluster_end - cluster_start, 0.0)
            weights = [
                max(int(scenes[k].get("snippet_words", 1)), 1)
                for k in range(i, j + 1)
            ]
            total_w = sum(weights)
            cursor = cluster_start
            for k_local, k in enumerate(range(i, j + 1)):
                share = (cluster_dur * weights[k_local] / total_w) if total_w else 0.0
                pre_assigned[k] = (cursor, cursor + share)
                cursor += share
            ids = [scenes[k]["scene_id"] for k in range(i, j + 1)]
            cluster_log.append(
                f"cluster {ids} [{cluster_start:.3f}..{cluster_end:.3f}] "
                f"(dur={cluster_dur:.3f}s), weights={weights}"
            )
        i = j + 1 if j > i else i + 1

    if cluster_log:
        _log(f"cluster safety-net: {len(cluster_log)} cluster(s) detected and split")
        for line in cluster_log:
            _log(f"  - {line}")
    else:
        _log("cluster safety-net: 0 clusters (semantic timings clean)")

    # ФАЗА B (midpoint): для оставшихся одиночных сцен — midpoint
    # boundary, с уважением к границам кластеров.
    boundaries = [0.0]
    for i in range(n - 1):
        # Если i и i+1 оба в одном cluster — boundary фиксирован разделением.
        if (i in pre_assigned and (i + 1) in pre_assigned
                and abs(pre_assigned[i][1] - pre_assigned[i + 1][0]) < 0.001):
            mid = pre_assigned[i][1]
        else:
            mid = (scenes[i]["sem_end"] + scenes[i + 1]["sem_start"]) / 2.0
            # Если правая сцена в кластере — не лезть внутрь его start.
            if (i + 1) in pre_assigned:
                mid = min(mid, pre_assigned[i + 1][0])
            # Если левая сцена в кластере — не уходить раньше её end.
            if i in pre_assigned:
                mid = max(mid, pre_assigned[i][1])
        # Монотонность и минимум-длительность.
        mid = max(mid, boundaries[-1] + min_tile_duration)
        boundaries.append(mid)
    boundaries.append(total_audio)

    # Защита: если последняя сцена слишком коротка (граница n-1 уже
    # близко к audio_end) — принимаем "last tile shorter than min" как
    # редкий edge case.
    for i, sc in enumerate(scenes):
        sc["tile_start"] = round(boundaries[i], 3)
        sc["tile_end"] = round(boundaries[i + 1], 3)
        sc["tile_duration"] = round(boundaries[i + 1] - boundaries[i], 3)
    return scenes


# ---------------------------------------------------------------------------
# Pre-flight
# ---------------------------------------------------------------------------

def preflight(
    ep_dir: Path,
    lang: str,
    gen_dir: Path,
    timings_dir: Path,
    no_subtitles: bool,
) -> dict[str, Path]:
    """Проверить наличие всех входов, NVENC, длительность 001 клипа.
    Возвращает dict-путей."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("ffmpeg/ffprobe не в PATH")
    if not _check_nvenc_available():
        raise RuntimeError(
            "h264_nvenc недоступен. Fallback на libx264 — это медленно. "
            "Скажи мне явно если хочешь так."
        )
    semantic = timings_dir / "scene_timings_semantic.json"
    audio = timings_dir / f"audio_{lang}_full.wav"
    align = timings_dir / f"alignment_{lang}.json"
    clip001 = gen_dir / f"001_{lang}.mp4"
    scenes_meta = (ep_dir / "work" / "images_only" if (ep_dir / "work" / "images_only").exists() else ep_dir / "images_only") / "scenes_images_only.json"

    missing: list[Path] = []
    # clip001 ОПЦИОНАЛЕН: если отсутствует, scene_001 будет обработана как
    # обычная статичная картинка (ken-burns из 001.jpeg). Это нормальный
    # режим для эпизодов, где специальный видео-intro не сгенерирован.
    required = [semantic, audio, scenes_meta]
    if not no_subtitles:
        required.append(align)
    for p in required:
        if not p.exists():
            missing.append(p)
    if missing:
        raise FileNotFoundError(
            "вход не найден: " + ", ".join(str(p) for p in missing)
        )

    clip001_opt: Path | None = clip001 if clip001.exists() else None
    if clip001_opt is None:
        print(f"[WARN] {clip001.name} не найден — scene_001 будет "
              f"обработана как картинка (ken-burns из 001.jpeg)",
              file=sys.stderr)

    # Проверка наличия картинок: по фактическому списку asset_index'ов
    # из scenes_images_only.json (без hardcode'a 192/204).
    try:
        meta_doc = json.loads(scenes_meta.read_text(encoding="utf-8"))
        scenes_in_meta = meta_doc.get("scenes") or []
        asset_idxs = sorted(set(
            int(s["id"].split("_")[1]) for s in scenes_in_meta if "id" in s
        ))
    except Exception as exc:  # noqa: BLE001
        raise FileNotFoundError(
            f"не удалось прочитать {scenes_meta}: {exc}"
        )

    missing_imgs: list[str] = []
    # asset_index=1 проверяем только если clip001 нет — иначе scene_001
    # рендерится из clip001, картинка 001.jpeg не нужна.
    needs_001_jpeg = clip001_opt is None
    for ai in asset_idxs:
        if ai == 1 and not needs_001_jpeg:
            continue
        p = _resolve_image(gen_dir, ai)
        if not p.exists():
            missing_imgs.append(p.name)
    if missing_imgs:
        raise FileNotFoundError(
            f"картинки не найдены ({len(missing_imgs)}): {missing_imgs[:5]} ..."
        )

    return {
        "semantic": semantic,
        "audio": audio,
        "align": align,
        "clip001": clip001_opt,
        "scenes_meta": scenes_meta,
    }


# ---------------------------------------------------------------------------
# Ken Burns filter expressions
# ---------------------------------------------------------------------------

def _kb_filter(camera: str, duration_sec: float,
                add_fade_in: bool, add_fade_out: bool,
                fps: int = TARGET_FPS) -> str:
    """Собрать -vf для одной картинки с Ken Burns + опциональным fade."""
    pre_w = TARGET_WIDTH * KB_OVERSAMPLE
    pre_h = TARGET_HEIGHT * KB_OVERSAMPLE
    pre_scale = (
        f"scale={pre_w}:{pre_h}:force_original_aspect_ratio=decrease,"
        f"pad={pre_w}:{pre_h}:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
    )

    n_frames = max(int(round(duration_sec * fps)), 1)
    cam = (camera or "static").lower()
    if cam == "slow_zoom_in":
        z_start, z_end = 1.0, 1.0 + KB_ZOOM_DELTA
        z_step = (z_end - z_start) / n_frames
        z_expr = f"'min({z_start}+{z_step:.8f}*on,{z_end})'"
        x_expr = "'iw/2-(iw/zoom/2)'"
        y_expr = "'ih/2-(ih/zoom/2)'"
    elif cam == "slow_zoom_out":
        z_start, z_end = 1.0 + KB_ZOOM_DELTA, 1.0
        z_step = (z_start - z_end) / n_frames
        z_expr = f"'max({z_start}-{z_step:.8f}*on,{z_end})'"
        x_expr = "'iw/2-(iw/zoom/2)'"
        y_expr = "'ih/2-(ih/zoom/2)'"
    elif cam == "slow_pan_right":
        z_const = KB_PAN_ZOOM
        x_max = f"(iw-iw/{z_const})"
        x_expr = f"'{x_max}*on/{n_frames}'"
        y_expr = f"'ih/2-(ih/{z_const}/2)'"
        z_expr = f"{z_const}"
    elif cam == "slow_pan_left":
        z_const = KB_PAN_ZOOM
        x_max = f"(iw-iw/{z_const})"
        x_expr = f"'{x_max}-{x_max}*on/{n_frames}'"
        y_expr = f"'ih/2-(ih/{z_const}/2)'"
        z_expr = f"{z_const}"
    elif cam == "tilt_down":
        z_const = KB_PAN_ZOOM
        y_max = f"(ih-ih/{z_const})"
        x_expr = f"'iw/2-(iw/{z_const}/2)'"
        y_expr = f"'{y_max}*on/{n_frames}'"
        z_expr = f"{z_const}"
    elif cam == "tilt_up":
        z_const = KB_PAN_ZOOM
        y_max = f"(ih-ih/{z_const})"
        x_expr = f"'iw/2-(iw/{z_const}/2)'"
        y_expr = f"'{y_max}-{y_max}*on/{n_frames}'"
        z_expr = f"{z_const}"
    elif cam == "static":
        z_expr = "1.0"
        x_expr = "0"
        y_expr = "0"
    else:
        # Дефолт — slow_zoom_in.
        z_start, z_end = 1.0, 1.0 + KB_ZOOM_DELTA
        z_step = (z_end - z_start) / n_frames
        z_expr = f"'min({z_start}+{z_step:.8f}*on,{z_end})'"
        x_expr = "'iw/2-(iw/zoom/2)'"
        y_expr = "'ih/2-(ih/zoom/2)'"

    zoompan = (
        f"zoompan=z={z_expr}:x={x_expr}:y={y_expr}"
        f":d=1:s={TARGET_WIDTH}x{TARGET_HEIGHT}:fps={fps}"
    )

    chain = [pre_scale, zoompan]
    fd = min(FADE_DURATION, max(duration_sec / 4.0, 0.05))
    if add_fade_in:
        chain.append(f"fade=t=in:st=0:d={fd:.3f}")
    if add_fade_out:
        chain.append(
            f"fade=t=out:st={max(duration_sec - fd, 0.0):.3f}:d={fd:.3f}"
        )
    chain.append("format=yuv420p")
    return ",".join(chain)


# ---------------------------------------------------------------------------
# Рендер сегментов через NVENC
# ---------------------------------------------------------------------------

def _nvenc_args() -> list[str]:
    return [
        "-c:v", "h264_nvenc",
        "-preset", NVENC_PRESET,
        "-cq", str(NVENC_CQ),
        "-rc", "vbr",
        "-profile:v", NVENC_PROFILE,
        "-pix_fmt", "yuv420p",
    ]


def _prepare_stereo_audio(
    ep_dir: Path, lang: str, episode: str, timings_dir: Path,
) -> Path:
    """Собрать stereo AAC аудио из исходных частей через concat demuxer
    с -c:a copy (без перекодирования, без потери качества).

    Используется ТОЛЬКО для финального mux. Не путать с
    `audio_<lang>_full.wav` (mono 16 kHz) — тот нужен для DTW/WhisperX.

    Возвращает путь к собранному файлу (audio_<lang>_stereo.m4a).
    Кэшируется — повторный запуск переиспользует существующий файл.

    Raises FileNotFoundError если нет исходных частей.
    Raises RuntimeError если параметры аудио частей несовместимы для concat copy.
    """
    inbox_lang = ep_dir / "input" / lang
    parts = sorted(inbox_lang.glob(f"{episode}-*-{lang}.mp4"))
    if not parts:
        raise FileNotFoundError(
            f"нет исходных mp4 для stream copy: {inbox_lang}/{episode}-*-{lang}.mp4. "
            f"Заливай оригиналы либо отключай stream-copy режим."
        )

    out_path = timings_dir / f"audio_{lang}_stereo.m4a"
    if out_path.exists() and out_path.stat().st_size > 0:
        _log(f"reuse cached stereo audio: {out_path.name}")
        return out_path

    # Проверить консистентность параметров аудио во всех частях.
    # concat demuxer + -c:a copy требует одинаковые codec/sample_rate/channels.
    probe_params: list[tuple[str, int, int]] = []
    for p in parts:
        proc = _run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=codec_name,sample_rate,channels",
             "-of", "default=nw=1:nk=1", str(p)],
            timeout=15,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffprobe failed for {p.name}: {proc.stderr.strip()}"
            )
        vals = [s.strip() for s in proc.stdout.strip().splitlines() if s.strip()]
        if len(vals) < 3:
            raise RuntimeError(f"ffprobe {p.name}: неожиданный вывод {vals!r}")
        probe_params.append((vals[0], int(vals[1]), int(vals[2])))
    if len(set(probe_params)) > 1:
        raise RuntimeError(
            f"параметры аудио частей {lang} не совпадают, stream copy через "
            f"concat demuxer невозможен: {probe_params}"
        )
    codec, sr, ch = probe_params[0]
    _log(f"stereo audio source: {len(parts)} parts, codec={codec}, "
         f"sr={sr}, ch={ch}")

    concat_list = timings_dir / f"_concat_audio_{lang}.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.as_posix()}'" for p in parts) + "\n",
        encoding="utf-8",
    )
    out_partial = out_path.with_suffix(".partial.m4a")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-map", "0:a:0",
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(out_partial),
    ]
    proc = _run(cmd, timeout=300)
    if proc.returncode != 0:
        concat_list.unlink(missing_ok=True)
        raise RuntimeError(
            f"stereo audio concat failed for {lang}: {proc.stderr.strip()}"
        )
    out_partial.replace(out_path)
    concat_list.unlink(missing_ok=True)
    _log(f"prepared stereo audio: {out_path.name} ({out_path.stat().st_size:,} bytes)")
    return out_path


def _run_ffmpeg_with_retry(cmd: list[str], label: str) -> None:
    """ffmpeg-вызов с retry на временные сбои NVENC."""
    last_err = ""
    for attempt, delay in enumerate(NVENC_RETRY_DELAYS):
        proc = _run(cmd, timeout=600)
        if proc.returncode == 0:
            return
        last_err = proc.stderr.strip()
        is_last = attempt == len(NVENC_RETRY_DELAYS) - 1
        # NVENC может быть временно занят (другая сессия не успела закрыть).
        is_retryable = (
            "OpenEncodeSessionEx" in last_err
            or "out of memory" in last_err.lower()
            or "device or resource busy" in last_err.lower()
        )
        if not is_retryable or is_last:
            break
        time.sleep(delay)
    raise RuntimeError(
        f"NVENC encode failed for {label}: {last_err[:500]}"
    )


def render_video_segment_scene001(
    src_clip: Path, tile_duration: float, out_path: Path,
) -> None:
    """Рендер scene_001 — обрезка клипа до tile_duration с fade-out
    в конце. Никакого fade-in (это начало фильма)."""
    fd = min(SCENE_001_TAIL_FADE, max(tile_duration / 4.0, 0.05))
    fade_out_start = max(tile_duration - fd, 0.0)
    vf = (
        f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,"
        f"fps={TARGET_FPS},"
        f"fade=t=out:st={fade_out_start:.3f}:d={fd:.3f},"
        f"format=yuv420p"
    )
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-t", f"{tile_duration:.3f}",
        "-i", str(src_clip),
        "-vf", vf,
        "-r", str(TARGET_FPS),
        "-an",
        *_nvenc_args(),
        str(out_path),
    ]
    _run_ffmpeg_with_retry(cmd, f"scene_001 ({src_clip.name})")


def render_image_segment(
    image_path: Path, tile_duration: float, camera: str,
    out_path: Path, is_last: bool,
) -> None:
    """Рендер scene_NNN (картинка с Ken Burns).

    Для всех средних сцен — fade in + fade out (плавный переход).
    Для последней — fade-in only (нет fade-out, плавное окончание).
    """
    add_fade_in = True
    add_fade_out = not is_last
    safe_dur = max(tile_duration, 0.5)
    vf = _kb_filter(camera, safe_dur, add_fade_in, add_fade_out)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        # КРИТИЧНО: -framerate ДО -loop -i, иначе input по умолчанию 25fps
        # и zoompan даёт T*25/30 ≈ 0.83*T секунд (drift 17%).
        "-framerate", str(TARGET_FPS),
        "-loop", "1", "-t", f"{safe_dur:.3f}",
        "-i", str(image_path),
        "-vf", vf,
        "-r", str(TARGET_FPS),
        "-an",
        *_nvenc_args(),
        str(out_path),
    ]
    _run_ffmpeg_with_retry(cmd, f"image {image_path.name}")


# Worker-функция должна быть top-level для ProcessPoolExecutor.
def _segment_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Один сегмент: рендер scene_001 (video) или картинки (Ken Burns)."""
    t0 = time.monotonic()
    try:
        if task["kind"] == "video":
            render_video_segment_scene001(
                Path(task["src"]), task["tile_duration"], Path(task["out"]),
            )
        else:
            render_image_segment(
                Path(task["src"]), task["tile_duration"], task["camera"],
                Path(task["out"]), task["is_last"],
            )
        return {
            "scene_id": task["scene_id"],
            "status": "ok",
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "scene_id": task["scene_id"],
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }


# ---------------------------------------------------------------------------
# SRT generation
# ---------------------------------------------------------------------------

def _flatten_words(alignment_doc: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for seg in alignment_doc.get("segments") or []:
        for w in seg.get("words") or []:
            if "start" not in w or "end" not in w:
                continue
            word = (w.get("word") or "").strip()
            if not word:
                continue
            out.append({
                "word": word,
                "start": float(w["start"]),
                "end": float(w["end"]),
            })
    out.sort(key=lambda x: x["start"])
    return out


def _wrap_two_lines(text: str, max_chars: int) -> str:
    """Разбить text на 2 строки по ближайшему пробелу к середине, если
    text > max_chars. Иначе вернуть как есть."""
    if len(text) <= max_chars:
        return text
    mid = len(text) // 2
    # Найти ближайший пробел к mid.
    left = text.rfind(" ", 0, mid)
    right = text.find(" ", mid)
    if left < 0 and right < 0:
        return text
    if left < 0:
        split = right
    elif right < 0:
        split = left
    else:
        split = left if (mid - left) <= (right - mid) else right
    return text[:split] + "\n" + text[split + 1:]


def generate_srt_cues(alignment_doc: dict[str, Any]) -> list[dict[str, Any]]:
    words = _flatten_words(alignment_doc)
    if not words:
        return []
    cues: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []
    cur_start: float | None = None

    def _finalize() -> None:
        nonlocal cur, cur_start
        if not cur:
            return
        start = cur_start if cur_start is not None else cur[0]["start"]
        end = cur[-1]["end"]
        text = " ".join(w["word"] for w in cur)
        text = _wrap_two_lines(text, SRT_MAX_CHARS_PER_LINE)
        cues.append({"start": start, "end": end, "text": text})
        cur = []
        cur_start = None

    for w in words:
        if not cur:
            cur.append(w)
            cur_start = w["start"]
            continue
        cand_words = cur + [w]
        cand_text = " ".join(x["word"] for x in cand_words)
        too_long_chars = len(cand_text) > SRT_MAX_CHARS_PER_LINE * SRT_MAX_LINES
        too_many_words = len(cur) >= SRT_MAX_WORDS_PER_CUE
        too_long_dur = (w["end"] - cur_start) > SRT_MAX_CUE_DURATION
        gap_before = w["start"] - cur[-1]["end"]
        natural_break = gap_before >= SRT_NATURAL_BREAK_GAP
        last_word_strip = cur[-1]["word"].rstrip()
        ends_with_punct = bool(last_word_strip) and last_word_strip[-1] in ".!?…"
        cue_dur_so_far = cur[-1]["end"] - cur_start

        should_finalize = (
            (too_long_chars or too_many_words or too_long_dur or natural_break
             or ends_with_punct)
            and cue_dur_so_far >= SRT_MIN_CUE_DURATION
        )

        if should_finalize:
            _finalize()
            cur.append(w)
            cur_start = w["start"]
        else:
            cur.append(w)

    _finalize()
    return cues


def render_srt(cues: list[dict[str, Any]]) -> str:
    L: list[str] = []
    for i, cue in enumerate(cues, start=1):
        L.append(str(i))
        L.append(f"{_fmt_srt_ts(cue['start'])} --> {_fmt_srt_ts(cue['end'])}")
        L.append(cue["text"])
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episode", required=True)
    parser.add_argument("--lang", required=True)
    parser.add_argument("--project", default="skazki")
    parser.add_argument("--output", default="")
    parser.add_argument("--no-subtitles", action="store_true")
    args = parser.parse_args()

    overall_t0 = time.monotonic()
    phase_times: dict[str, float] = {}

    lang = args.lang.lower()
    ep_dir = PROJECT_ROOT / args.project / args.episode
    gen_dir = (ep_dir / "work" / "images_only" if (ep_dir / "work" / "images_only").exists() else ep_dir / "images_only") / "generated"
    timings_dir = (ep_dir / "work" / "timings" if (ep_dir / "work" / "timings").exists() else ep_dir / "timings")
    out_root = ep_dir / "output" / lang
    out_root.mkdir(parents=True, exist_ok=True)
    if args.output:
        final_path = Path(args.output)
    else:
        final_path = out_root / f"{args.episode}_{lang}_v2.mp4"
    tmp_dir = out_root / "tmp"
    seg_dir = tmp_dir / "segments"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)
    final_partial = final_path.with_suffix(".partial.mp4")

    # Pre-flight.
    try:
        paths = preflight(ep_dir, lang, gen_dir, timings_dir, args.no_subtitles)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR pre-flight: {exc}", file=sys.stderr)
        return 1

    # Загрузка тайминга + контигуальные tile-границы.
    scenes, total_audio = load_scenes_for_lang(
        paths["semantic"], lang, paths["scenes_meta"],
    )
    scenes = compute_tile_boundaries(scenes, total_audio)
    _log(f"loaded {len(scenes)} scenes for lang={lang}, "
         f"total audio={total_audio:.3f}s")

    # Проверка clip001 длительности (только если есть видео-intro).
    needed_dur_for_scene001 = scenes[0]["tile_duration"]
    clip001_dur: float | None = None
    if paths["clip001"] is not None:
        clip001_dur = _ffprobe_duration(paths["clip001"])
        _log(f"001_{lang}.mp4 actual duration: {clip001_dur:.3f}s, "
             f"required for scene_001 tile: {needed_dur_for_scene001:.3f}s")
        if clip001_dur < needed_dur_for_scene001 - 0.05:
            print(
                f"ERROR: 001_{lang}.mp4 ({clip001_dur:.2f}s) короче чем нужно "
                f"для scene_001 в этом языке ({needed_dur_for_scene001:.2f}s). "
                f"Перегенерируй клип под язык.",
                file=sys.stderr,
            )
            return 1
    else:
        _log(f"clip001 отсутствует — scene_001 будет рендериться как картинка "
             f"(ken-burns из 001.jpeg), tile_duration={needed_dur_for_scene001:.3f}s")

    # Сохранить отладочный JSON с tile-границами.
    debug_doc = {
        "lang": lang,
        "total_audio_duration": total_audio,
        "scene_001_clip_duration": clip001_dur,
        "scene_001_tile_duration": needed_dur_for_scene001,
        "scenes": [
            {
                "scene_id": s["scene_id"],
                "sem_start": s["sem_start"],
                "sem_end": s["sem_end"],
                "sem_duration": s["sem_duration"],
                "tile_start": s["tile_start"],
                "tile_end": s["tile_end"],
                "tile_duration": s["tile_duration"],
                "camera": s["camera"],
            }
            for s in scenes
        ],
    }
    (out_root / f"scene_tiling_{lang}.json").write_text(
        json.dumps(debug_doc, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    # Подготовить задачи для параллельного рендера.
    tasks: list[dict[str, Any]] = []
    seg_paths: list[Path] = []
    for i, s in enumerate(scenes):
        sid = s["scene_id"]
        seg_path = seg_dir / f"seg_{s['asset_index']:03d}.mp4"
        seg_paths.append(seg_path)
        is_last = (i == len(scenes) - 1)
        if s["asset_index"] == 1 and paths["clip001"] is not None:
            # Есть видео-intro — рендерим через render_video_segment_scene001
            tasks.append({
                "scene_id": sid,
                "kind": "video",
                "src": str(paths["clip001"]),
                "tile_duration": s["tile_duration"],
                "camera": s["camera"],
                "is_last": is_last,
                "out": str(seg_path),
            })
        else:
            # Картинка (включая scene_001, если нет clip001 — берём 001.{jpeg|jpg|png})
            img = _resolve_image(gen_dir, s['asset_index'])
            tasks.append({
                "scene_id": sid,
                "kind": "image",
                "src": str(img),
                "tile_duration": s["tile_duration"],
                "camera": s["camera"],
                "is_last": is_last,
                "out": str(seg_path),
            })

    # Параллельный рендер сегментов.
    _log(f"rendering {len(tasks)} segments with {PARALLEL_SEGMENTS} parallel NVENC workers...")
    phase_t0 = time.monotonic()
    last_print = 0.0
    completed = 0
    failures: list[dict[str, Any]] = []
    with cf.ThreadPoolExecutor(max_workers=PARALLEL_SEGMENTS) as ex:
        futs = {ex.submit(_segment_worker, t): t for t in tasks}
        for fut in cf.as_completed(futs):
            res = fut.result()
            completed += 1
            if res.get("status") != "ok":
                failures.append(res)
            now = time.monotonic()
            if (now - last_print >= PROGRESS_INTERVAL_SEC
                    or completed == len(tasks) or completed == 1):
                elapsed = now - phase_t0
                avg = elapsed / completed
                eta = avg * (len(tasks) - completed)
                _log(
                    f"  segment {completed}/{len(tasks)} "
                    f"({100*completed/len(tasks):.1f}%) | "
                    f"avg {avg:.2f}s/seg | "
                    f"ETA {int(eta)//60}m {int(eta)%60:02d}s | "
                    f"failed {len(failures)}"
                )
                last_print = now
    phase_times["segments"] = time.monotonic() - phase_t0
    if failures:
        print(f"ERROR: {len(failures)} segments failed:", file=sys.stderr)
        for f in failures[:10]:
            print(f"  {f}", file=sys.stderr)
        return 2
    _log(f"all segments rendered in {phase_times['segments']:.1f}s")

    # Concat сегментов.
    phase_t0 = time.monotonic()
    concat_list = tmp_dir / "concat_list.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.as_posix()}'" for p in seg_paths) + "\n",
        encoding="utf-8",
    )
    video_only = tmp_dir / "video_only.mp4"
    _log(f"concat {len(seg_paths)} segments -> {video_only.name}")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-c", "copy",
        str(video_only),
    ]
    proc = _run(cmd, timeout=600)
    if proc.returncode != 0:
        print(f"ERROR concat: {proc.stderr.strip()}", file=sys.stderr)
        return 3
    phase_times["concat"] = time.monotonic() - phase_t0

    # Drift fix: подтягиваем длину видео под аудио через tpad clone.
    # NVENC + per-segment frame quantization на 30fps × 193 сегмента
    # суммарно даёт ~100-200ms shortage. Без этого -shortest в финальном
    # mux отрезает конец аудио (рассинхрон в финале).
    phase_t0 = time.monotonic()
    video_dur = _ffprobe_duration(video_only)
    drift_sec = total_audio - video_dur
    if drift_sec > 0.05:
        _log(f"drift fix: video={video_dur:.3f}s, audio={total_audio:.3f}s, "
             f"padding +{drift_sec*1000:.0f}ms via tpad clone")
        video_padded = tmp_dir / "video_padded.mp4"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(video_only),
            "-vf", f"tpad=stop_mode=clone:stop_duration={drift_sec:.3f}",
            "-r", str(TARGET_FPS),
            "-an",
            *_nvenc_args(),
            str(video_padded),
        ]
        proc = _run(cmd, timeout=600)
        if proc.returncode != 0:
            _log(f"WARNING tpad failed: {proc.stderr.strip()[:200]}")
        else:
            video_only = video_padded
            new_dur = _ffprobe_duration(video_only)
            _log(f"drift fix done: new video_dur={new_dur:.3f}s "
                 f"(remaining drift={(total_audio-new_dur)*1000:+.0f}ms)")
    elif drift_sec < -0.05:
        _log(f"NOTE: video longer than audio by {-drift_sec*1000:.0f}ms "
             f"(will be -shortest-truncated, no fix needed)")
    else:
        _log(f"drift OK: {drift_sec*1000:+.0f}ms, no padding needed")
    phase_times["drift_fix"] = time.monotonic() - phase_t0

    # Генерация SRT.
    cues: list[dict[str, Any]] = []
    srt_path = out_root / f"{lang}_subtitles.srt"
    if not args.no_subtitles:
        phase_t0 = time.monotonic()
        align_doc = json.loads(paths["align"].read_text(encoding="utf-8"))
        cues = generate_srt_cues(align_doc)
        srt_text = render_srt(cues)
        srt_path.write_text(srt_text, encoding="utf-8")
        _log(f"SRT generated: {len(cues)} cues -> {srt_path.name}")
        phase_times["srt_generation"] = time.monotonic() - phase_t0
    else:
        _log("--no-subtitles: skipping SRT generation")

    # Burn-in субтитров.
    if not args.no_subtitles and cues:
        phase_t0 = time.monotonic()
        # ffmpeg subtitles filter требует POSIX-стиль пути + escape `:`.
        srt_escaped = str(srt_path).replace("\\", "/").replace(":", "\\:")
        # Fix 3: уменьшаем толщину обводки. libass поддерживает дробные
        # значения Outline; на проблемных версиях fallback на Outline=1.
        style = (
            "FontName=Inter,FontSize=22,"
            "PrimaryColour=&H00FFFFFF&,"
            "OutlineColour=&H00000000&,"
            "BorderStyle=1,Outline=1.3,Shadow=0,"
            "Alignment=2,MarginV=40"
        )
        vf = f"subtitles='{srt_escaped}':force_style='{style}'"
        video_with_subs = tmp_dir / "video_with_subs.mp4"
        _log(f"burning subtitles -> {video_with_subs.name}")
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(video_only),
            "-vf", vf,
            "-r", str(TARGET_FPS),
            "-an",
            *_nvenc_args(),
            str(video_with_subs),
        ]
        proc = _run(cmd, timeout=1800)
        if proc.returncode != 0:
            # Если Inter не найден — попробуем Arial.
            if "FontName" in style and "Inter" in style:
                _log("WARNING: subtitle burn failed; retrying with Arial font")
                style_retry = style.replace("FontName=Inter", "FontName=Arial")
                vf_retry = f"subtitles='{srt_escaped}':force_style='{style_retry}'"
                cmd[cmd.index(vf)] = vf_retry
                proc = _run(cmd, timeout=1800)
            if proc.returncode != 0:
                print(f"ERROR subtitle burn: {proc.stderr.strip()}",
                      file=sys.stderr)
                return 4
        phase_times["subtitle_burn"] = time.monotonic() - phase_t0
        muxin_video = video_with_subs
    else:
        muxin_video = video_only

    # Финальный mux с аудио.
    phase_t0 = time.monotonic()
    # КРИТИЧНО: для финального mux используем ОРИГИНАЛЬНЫЙ stereo 48 kHz AAC
    # из исходных частей через stream copy (без потери качества). НЕ моно 16 kHz
    # `paths["audio"]` — тот файл нужен только для DTW/WhisperX alignment.
    try:
        stereo_audio = _prepare_stereo_audio(
            ep_dir, lang, args.episode, timings_dir,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR prepare stereo audio: {exc}", file=sys.stderr)
        return 5

    _log(f"final mux -> {final_path.name}")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(muxin_video),
        "-i", str(stereo_audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "copy",
        "-shortest",
        "-movflags", "+faststart",
        "-f", "mp4",
        str(final_partial),
    ]
    proc = _run(cmd, timeout=900)
    if proc.returncode != 0:
        print(f"ERROR final mux: {proc.stderr.strip()}", file=sys.stderr)
        return 5
    final_partial.replace(final_path)
    phase_times["mux"] = time.monotonic() - phase_t0

    # Probe финал.
    final_info = _ffprobe_video_info(final_path)
    final_dur = float(final_info["format"]["duration"])
    final_size = final_path.stat().st_size

    # Cleanup tmp.
    shutil.rmtree(tmp_dir, ignore_errors=True)

    total_elapsed = time.monotonic() - overall_t0
    drift_ms = (final_dur - total_audio) * 1000

    # Финальный отчёт.
    print()
    print("=== BUILD DONE ===")
    print(f"Episode: {args.episode}  Lang: {lang}")
    print(f"Output: {final_path}")
    print(f"  size: {final_size/1048576:.1f} MB ({final_size} bytes)")
    print(f"  duration: {_fmt_mmss(final_dur)} ({final_dur:.3f}s)")
    print(f"  audio:    {_fmt_mmss(total_audio)} ({total_audio:.3f}s)")
    print(f"  drift:    {drift_ms:+.1f}ms")
    if not args.no_subtitles:
        avg_cue = (
            sum(c["end"] - c["start"] for c in cues) / max(len(cues), 1)
            if cues else 0
        )
        print(f"SRT: {srt_path}")
        print(f"  cues: {len(cues)}")
        print(f"  avg cue duration: {avg_cue:.2f}s")
    print()
    print("Wall times:")
    for ph, t in phase_times.items():
        print(f"  {ph}: {t:.1f}s")
    print(f"  TOTAL: {int(total_elapsed)//60}m {int(total_elapsed)%60:02d}s")
    print()
    print("Cost: $0 (no LLM)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
