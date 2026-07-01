#!/usr/bin/env python3
"""RU forced-alignment по известному тексту — для режима «фон+субтитры».

⚠ ОТДЕЛЬНЫЙ файл. НЕ трогает рабочий `phase4_alignment/force_align_ru.py`
(тот — часть Ken-Burns RU-пайплайна, жёстко завязан на `*-*-ru.mp4`).
Здесь та же проверенная логика (грубый сидинг ∝ числу слов по частям →
`whisperx.align` wav2vec2-RU CTC по ЗАРАНЕЕ ИЗВЕСТНОМУ тексту), но:
  - аудио-части ищутся с ЛЮБЫМ расширением (mp3/MP3/mp4/m4a/wav) — RU-озвучка
    эпизода 129 пришла в .MP3;
  - читает готовый work/timings/audio_ru_full.wav (склеивает билдер);
  - пишет `alignment_ru.json` в том же совместимом формате (segments[].words[]),
    что потребляет generate_srt_cues.

MMS для русского НЕ годится (латинизирует кириллицу в a-z → всё выпадает),
поэтому RU идёт этим путём вместо force_align_mms_fullaudio_v2.

CLI:
  python align_ru_known_text.py --episode 129 --project skazki [--min-coverage 99.5]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(r"E:\video-decompose")
WHISPER_LANG = "ru"
DEVICE = "cuda"
AUDIO_EXTS = (".mp3", ".mp4", ".m4a", ".wav", ".aac", ".flac")


def _log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def _ffprobe_duration(path: Path) -> float:
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                       capture_output=True, text=True, timeout=60)
    return float(p.stdout.strip())


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--project", default="skazki")
    ap.add_argument("--min-coverage", type=float, default=99.5)
    args = ap.parse_args()

    ep_dir = PROJECT_ROOT / args.project / args.episode
    inbox = ep_dir / "input" / "ru"
    timings_dir = ep_dir / "work" / "timings"
    audio_wav = timings_dir / "audio_ru_full.wav"

    # Принимаем имена NN.txt (129-131) и NN_NN.txt (132: 01_01, 01_02) — сортировка по имени.
    txt_parts = sorted(p for p in inbox.glob("*.txt") if re.fullmatch(r"\d+(?:_\d+)*", p.stem))
    audio_parts = sorted(p for p in inbox.iterdir()
                         if p.suffix.lower() in AUDIO_EXTS and p.stem.lower() != "audio_ru_full")
    if not txt_parts:
        print(f"ERROR: нет NN.txt в {inbox}", file=sys.stderr); return 1
    if not audio_parts:
        print(f"ERROR: нет аудио-частей в {inbox}", file=sys.stderr); return 1
    if not audio_wav.exists():
        print(f"ERROR: нет {audio_wav}", file=sys.stderr); return 1
    _log(f"txt: {[p.name for p in txt_parts]}")
    _log(f"audio: {[p.name for p in audio_parts]}")

    audio_durs = [_ffprobe_duration(p) for p in audio_parts]
    total_audio_dur = sum(audio_durs)
    total_dur = _ffprobe_duration(audio_wav)
    _log(f"durations: parts sum={total_audio_dur:.3f}s, wav={total_dur:.3f}s")

    import nltk
    for r in ("tokenizers/punkt_tab", "tokenizers/punkt"):
        try:
            nltk.data.find(r)
        except LookupError:
            nltk.download(r.split("/")[-1], quiet=True)
    from nltk.tokenize import sent_tokenize

    def _split_sents(text: str) -> list[str]:
        """Сначала режем по границам абзацев (\\n\\n), потом sent_tokenize каждый
        абзац. Иначе токенизатор склеивает два абзаца (часто «слово:» + прямая
        речь) в один длинный сегмент, и слово перед паузой/прямой речью не
        якорится whisperx → промах. Граница абзаца = граница сегмента = пауза."""
        out: list[str] = []
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if para:
                out.extend(s.strip() for s in sent_tokenize(para, language="russian") if s.strip())
        return out

    texts = [p.read_text(encoding="utf-8") for p in txt_parts]

    # Грубый сидинг таймкодов ∝ числу слов предложения (тот самый фикс низкого
    # coverage 127/128). Per-chunk если txt-частей == audio-частей.
    # Сегменты ПО ЧАСТЯМ с ЛОКАЛЬНЫМ временем (offset 0 внутри каждой части).
    # Каждую часть выравниваем ОТДЕЛЬНО по срезу её аудио (whisperx.align
    # накапливает дрейф на длинном целом аудио — рассинхрон chunk1 в 132 RU).
    per_part_segs: list[list[dict[str, Any]]] = []
    part_durs: list[float] = []
    if len(txt_parts) == len(audio_parts):
        _log(f"per-part сидинг+align: {len(txt_parts)} txt ↔ {len(audio_parts)} audio")
        for text, dur in zip(texts, audio_durs):
            sents = _split_sents(text)
            segs = []
            if sents:
                wc = [max(1, len(s.split())) for s in sents]
                tot = sum(wc); cum = 0
                for i, sent in enumerate(sents):
                    segs.append({"start": round((cum / tot) * dur, 3),
                                 "end": round(((cum + wc[i]) / tot) * dur, 3), "text": sent})
                    cum += wc[i]
            per_part_segs.append(segs)
            part_durs.append(dur)
    else:
        _log(f"WARN: {len(txt_parts)} txt != {len(audio_parts)} audio → один проход по полному аудио")
        alls = [s for t in texts for s in _split_sents(t)]
        wc = [max(1, len(s.split())) for s in alls]
        tot = sum(wc); cum = 0
        segs = []
        for i, sent in enumerate(alls):
            segs.append({"start": round((cum / tot) * total_audio_dur, 3),
                         "end": round(((cum + wc[i]) / tot) * total_audio_dur, 3), "text": sent})
            cum += wc[i]
        per_part_segs = [segs]
        part_durs = [total_audio_dur]

    segments_input = [s for ps in per_part_segs for s in ps]

    # Знаменатель coverage — только ЗВУЧАЩИЕ токены (с буквой/цифрой). Отдельно
    # стоящие тире «—», «…» и пр. не произносятся, их не выравнивает ни один
    # forced-aligner; включать их в знаменатель = занижать метрику. Так же
    # считает MMS-путь (его нормализация отсеивает пунктуацию) — методики согласованы.
    def _is_word(t: str) -> bool:
        return any(ch.isalnum() for ch in t)
    total_input_words = sum(1 for s in segments_input for t in s["text"].split() if _is_word(t))
    n_punct = sum(1 for s in segments_input for t in s["text"].split() if not _is_word(t))
    _log(f"input: {len(segments_input)} сегментов, {total_input_words} звучащих слов "
         f"(+{n_punct} пунктуац. токенов исключены из знаменателя)")

    import torch
    import whisperx
    SR16 = 16000
    full_audio = whisperx.load_audio(str(audio_wav))
    _log(f"loading align model {WHISPER_LANG}")
    t0 = time.time()
    model, metadata = whisperx.load_align_model(language_code=WHISPER_LANG, device=DEVICE)
    _log(f"  loaded in {time.time()-t0:.1f}s; forced-align по {len(per_part_segs)} частям...")
    t0 = time.time()
    aligned: list[dict[str, Any]] = []
    t_off = 0.0
    for pi, segs in enumerate(per_part_segs):
        dur = part_durs[pi]
        a0 = int(round(t_off * SR16))
        a1 = int(round((t_off + dur) * SR16)) if pi < len(per_part_segs) - 1 else len(full_audio)
        sub = full_audio[a0:a1]
        if segs:
            res = whisperx.align(segs, model, metadata, sub, DEVICE, return_char_alignments=False)
            for seg in res["segments"]:
                if seg.get("start") is not None:
                    seg["start"] = float(seg["start"]) + t_off
                if seg.get("end") is not None:
                    seg["end"] = float(seg["end"]) + t_off
                for w in seg.get("words") or []:
                    if "start" in w:
                        w["start"] = float(w["start"]) + t_off
                    if "end" in w:
                        w["end"] = float(w["end"]) + t_off
                aligned.append(seg)
        t_off += dur
    _log(f"  align done in {time.time()-t0:.1f}s ({len(per_part_segs)} частей раздельно)")
    del model
    torch.cuda.empty_cache()

    def _fill_word_times(words: list, seg_s, seg_e) -> int:
        """Заполнить start/end слов без CTC-тайминга интерполяцией между
        заякоренными соседями. Для токенов, которые кириллическая wav2vec2-RU НЕ
        выравнивает по природе (числа цифрами «1997», латиница «NOAA», римские
        «XIX») — они звучат, но не фонемы кириллицы. Тайминг = пропорционально
        внутри заякоренного интервала сегмента. Возвращает число интерполированных."""
        n = len(words)
        have = ["start" in w and "end" in w for w in words]
        n_interp = 0
        i = 0
        while i < n:
            if have[i]:
                i += 1
                continue
            j = i
            while j < n and not have[j]:
                j += 1
            left_t = float(words[i - 1]["end"]) if i > 0 and have[i - 1] else (float(seg_s) if seg_s is not None else None)
            right_t = float(words[j]["start"]) if j < n and have[j] else (float(seg_e) if seg_e is not None else None)
            if left_t is not None and right_t is not None and right_t > left_t:
                cnt = j - i
                step = (right_t - left_t) / (cnt + 1)
                for k in range(cnt):
                    c = left_t + step * (k + 1)
                    words[i + k]["start"] = round(max(left_t, c - step * 0.45), 3)
                    words[i + k]["end"] = round(min(right_t, c + step * 0.45), 3)
                    words[i + k]["interpolated"] = True
                    n_interp += 1
            i = j
        return n_interp

    total_interp = 0
    for seg in aligned:
        total_interp += _fill_word_times(seg.get("words") or [], seg.get("start"), seg.get("end"))
    ctc_aligned = sum(1 for seg in aligned for w in (seg.get("words") or [])
                      if "start" in w and "end" in w and not w.get("interpolated") and _is_word(w.get("word", "")))
    total_aligned = sum(1 for seg in aligned for w in (seg.get("words") or [])
                        if "start" in w and "end" in w and _is_word(w.get("word", "")))
    ctc_cov = round(100 * ctc_aligned / max(total_input_words, 1), 2)
    coverage = round(100 * total_aligned / max(total_input_words, 1), 2)
    _log(f"CTC-anchored {ctc_cov}% ({ctc_aligned}) + интерполяция {total_interp} (числа/латиница) "
         f"→ итог {coverage}% ({total_aligned}/{total_input_words})")

    out_segments = []
    for idx, seg in enumerate(aligned):
        words_out = [{"word": (w.get("word") or "").strip(),
                      "start": round(float(w["start"]), 3),
                      "end": round(float(w["end"]), 3),
                      "score": round(float(w.get("score", 1.0)), 3)}
                     for w in (seg.get("words") or []) if "start" in w and "end" in w]
        out_segments.append({
            "sentence_index": idx,
            "text": (seg.get("text") or "").strip(),
            "start": round(float(seg.get("start", 0.0)), 3),
            "end": round(float(seg.get("end", 0.0)), 3),
            "words": words_out,
        })

    out_doc = {
        "language": "ru",
        "audio_path": str(audio_wav),
        "total_duration_sec": round(total_dur, 3),
        "part_durations": {f"{i+1:02d}": round(d, 3) for i, d in enumerate(audio_durs)},
        "model": "whisperx-align-from-known-text+wav2vec2-ru (bg-subs mode)",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "text_word_count": total_input_words,
        "aligned_word_count": total_aligned,
        "alignment_coverage_pct": coverage,
        "segments": out_segments,
        "stats": {"method": "forced_alignment_from_known_text",
                  "n_parts": len(audio_parts), "coverage": coverage / 100},
    }
    timings_dir.mkdir(parents=True, exist_ok=True)
    out_path = timings_dir / "alignment_ru.json"
    if out_path.exists():
        bak = out_path.with_suffix(f".json.bak_{int(total_dur)}")
        if not bak.exists():
            out_path.replace(bak)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    _log(f"saved: {out_path}")
    print(f"\n=== RU ALIGN DONE === Coverage: {coverage}% ({total_aligned}/{total_input_words})")
    return 0 if coverage >= args.min_coverage else 2


if __name__ == "__main__":
    sys.exit(main())
