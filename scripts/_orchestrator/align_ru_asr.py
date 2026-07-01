#!/usr/bin/env python3
"""RU выравнивание через ASR-привязку — для аудио С ПАУЗАМИ (эп.132, истории для сна).

⚠ ОТДЕЛЬНЫЙ файл. whisperx.align (force_align_ru / align_ru_known_text) уплывает на
длинном аудио с паузами между фразами (документалка): сидинг ∝ слов не знает пауз,
forced-align накапливает дрейф (132 RU chunk1: рассинхрон ~7с). Здесь надёжный subtitle-
стандарт: faster_whisper transcribe (VAD + word-timestamps = ТОЧНЫЕ тайминги речи) →
авторский текст привязывается к ASR-словам через difflib (sequence alignment), беря
тайминги ASR; слова без пары (числа цифрами/латиница, где ASR расходится) — интерполяция.

CLI:
  python align_ru_asr.py --episode 132 --project skazki [--min-coverage 99.5]
"""
from __future__ import annotations

import argparse
import json
import re
import difflib
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(r"E:\video-decompose")


def _log(msg: str) -> None:
    import sys
    print(f"[{datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def _norm(w: str) -> str:
    # оставляем буквы/цифры любого языка (кириллица, латиница с диакритикой ă/î/ș…)
    return re.sub(r"[^\w]", "", w.lower(), flags=re.UNICODE)


def _is_word(t: str) -> bool:
    return any(c.isalnum() for c in t)


def main() -> int:
    import sys
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--lang", default="ru")
    ap.add_argument("--project", default="skazki")
    ap.add_argument("--min-coverage", type=float, default=99.5)
    ap.add_argument("--model", default="large-v3")
    args = ap.parse_args()

    lang = args.lang.lower()
    ep = PROJECT_ROOT / args.project / args.episode
    inbox = ep / "input" / lang
    timings = ep / "work" / "timings"
    wav = timings / f"audio_{lang}_full.wav"
    if not wav.exists():
        print(f"ERROR: нет {wav}", file=sys.stderr)
        return 1

    txt_parts = sorted(p for p in inbox.glob("*.txt") if re.fullmatch(r"\d+(?:_\d+)*", p.stem))
    if not txt_parts:
        print(f"ERROR: нет NN.txt в {inbox}", file=sys.stderr)
        return 1

    import nltk
    for r in ("tokenizers/punkt_tab", "tokenizers/punkt"):
        try:
            nltk.data.find(r)
        except LookupError:
            nltk.download(r.split("/")[-1], quiet=True)
    from nltk.tokenize import sent_tokenize

    nltk_lang = {"ru": "russian", "ro": "romanian", "de": "german",
                 "pl": "polish", "it": "italian"}.get(lang, "english")

    def split_sents(text: str) -> list[str]:
        out = []
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if not para:
                continue
            try:
                ss = sent_tokenize(para, language=nltk_lang)
            except LookupError:
                ss = sent_tokenize(para, language="english")
            out.extend(s.strip() for s in ss if s.strip())
        return out

    # авторский текст → предложения → слова с привязкой к предложению
    sents = [s for p in txt_parts for s in split_sents(p.read_text(encoding="utf-8"))]
    author: list[tuple[str, int]] = []  # (оригинальное слово, индекс предложения)
    for si, sent in enumerate(sents):
        for w in sent.split():
            author.append((w, si))
    n_words = sum(1 for w, _ in author if _is_word(w))
    _log(f"автор: {len(sents)} предложений, {n_words} звучащих слов")

    # ASR с точными таймингами (VAD)
    from faster_whisper import WhisperModel
    _log(f"transcribe {wav.name} ({args.model}, VAD, word-level)...")
    model = WhisperModel(args.model, device="cuda", compute_type="float16")
    segs, _info = model.transcribe(str(wav), language=lang, word_timestamps=True,
                                   vad_filter=True, vad_parameters={"min_silence_duration_ms": 400})
    asr: list[tuple[str, float, float]] = []
    for s in segs:
        for w in (s.words or []):
            asr.append((w.word.strip(), float(w.start), float(w.end)))
    _log(f"ASR: {len(asr)} слов, длит до {asr[-1][2]:.1f}s" if asr else "ASR: пусто")

    # выравнивание последовательностей: авторские слова ↔ ASR-слова (по норме)
    a_norm = [_norm(w) for w, _ in author]
    s_norm = [_norm(w) for w, _, _ in asr]
    sm = difflib.SequenceMatcher(None, a_norm, s_norm, autojunk=False)
    times: list[tuple[float, float] | None] = [None] * len(author)
    matched = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("equal", "replace"):
            for k in range(min(i2 - i1, j2 - j1)):
                times[i1 + k] = (asr[j1 + k][1], asr[j1 + k][2])
                if tag == "equal":
                    matched += 1
    # интерполяция слов без пары (числа цифрами/латиница/несовпадения) между соседями
    n = len(author)
    n_interp = 0
    i = 0
    while i < n:
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < n and times[j] is None:
            j += 1
        left = times[i - 1][1] if i > 0 and times[i - 1] else None
        right = times[j][0] if j < n and times[j] else None
        if left is not None and right is not None and right > left:
            step = (right - left) / (j - i + 1)
            for k in range(j - i):
                c = left + step * (k + 1)
                times[i + k] = (round(max(left, c - step * 0.45), 3), round(min(right, c + step * 0.45), 3))
                if _is_word(author[i + k][0]):
                    n_interp += 1
        i = j

    # сборка сегментов по предложениям
    out_segments = []
    for si in range(len(sents)):
        words_out = []
        for wi, (w, s_idx) in enumerate(author):
            if s_idx != si or times[wi] is None:
                continue
            words_out.append({"word": w, "start": round(times[wi][0], 3),
                              "end": round(times[wi][1], 3), "score": 1.0})
        if words_out:
            out_segments.append({"sentence_index": si, "text": sents[si].strip(),
                                 "start": words_out[0]["start"], "end": words_out[-1]["end"],
                                 "words": words_out})

    placed = sum(1 for wi, (w, _) in enumerate(author) if times[wi] is not None and _is_word(w))
    ctc_cov = round(100 * matched / max(n_words, 1), 2)
    coverage = round(100 * placed / max(n_words, 1), 2)
    _log(f"ASR-match {ctc_cov}% ({matched}) + интерполяция {n_interp} → итог {coverage}% ({placed}/{n_words})")

    total_dur = float(asr[-1][2]) if asr else 0.0
    out_doc = {
        "language": lang, "audio_path": str(wav),
        "total_duration_sec": round(total_dur, 3),
        "model": f"faster-whisper-{args.model} ASR-anchored (VAD) + author-text sequence-align",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "text_word_count": n_words, "aligned_word_count": placed,
        "alignment_coverage_pct": coverage,
        "segments": out_segments,
        "stats": {"method": "asr_anchored_sequence_align", "asr_match": matched,
                  "interpolated": n_interp, "asr_words": len(asr)},
    }
    timings.mkdir(parents=True, exist_ok=True)
    out_path = timings / f"alignment_{lang}.json"
    if out_path.exists():
        bak = out_path.with_suffix(f".json.bak_asr_{int(total_dur)}")
        if not bak.exists():
            import shutil
            shutil.copy2(out_path, bak)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    _log(f"saved: {out_path}")
    print(f"\n=== RU ASR-ALIGN DONE === Coverage: {coverage}% ({placed}/{n_words})")
    return 0 if coverage >= args.min_coverage else 2


if __name__ == "__main__":
    import sys
    sys.exit(main())
