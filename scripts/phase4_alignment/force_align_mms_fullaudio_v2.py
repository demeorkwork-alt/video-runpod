"""
⚠ V2 ISOLATED ⚠ — НЕ затрагивает основные scripts.
Универсальная версия force_align_sq_mms_fullaudio.py — поддерживает
ЛЮБОЙ MMS-supported язык (sq, ro, и любой из 1130 MMS).

================================================================
ЦЕЛЬ
================================================================
SQ: с этим подходом получили 99.26% (vs 55% старого MMS_FA sliding).
Проверить даст ли ≥98% для RO (текущий wav2vec2 = 93.84%).

================================================================
ОТЛИЧИЯ ОТ sq версии
================================================================
- Принимает --lang (любой)
- Hard-restrict убран
- Та же логика: full-audio forced-align БЕЗ sliding window
- Та же dash-split обработка (для языков с hyphenated words)
- Бэкап existing alignment_<lang>.json как _bak_pre_v2

CLI:
  python force_align_mms_fullaudio_v2.py --episode 124 --lang ro
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(r"E:\video-decompose")
ENCODER_CHUNK_SEC = 60.0


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", file=sys.stderr, flush=True)


def normalize_for_mms(word: str) -> list[str]:
    """MMS-FA vocab: a-z + apostrophe. Dash = blank (split на parts)."""
    w = unicodedata.normalize("NFKD", word).lower()
    w = "".join(c for c in w if not unicodedata.combining(c))
    w = w.replace("ø", "o").replace("ł", "l").replace("đ", "d") \
         .replace("þ", "th").replace("ß", "ss")
    parts_raw = re.split(r"-+", w)
    out = []
    for p in parts_raw:
        clean = re.sub(r"[^a-z']", "", p)
        if clean:
            out.append(clean)
    return out


NLTK_LANG_MAP = {
    "ru": "russian", "de": "german", "it": "italian", "pl": "polish",
    "en": "english", "ro": "romanian", "sq": "english",  # sq fallback
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", required=True)
    parser.add_argument("--lang", required=True,
                        help="любой MMS-supported lang (ro, sq, и т.д.)")
    parser.add_argument("--project", default="skazki")
    parser.add_argument("--encoder-chunk-sec", type=float, default=ENCODER_CHUNK_SEC)
    args = parser.parse_args()

    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    lang = args.lang.lower()
    ep_dir = PROJECT_ROOT / args.project / args.episode
    timings_dir = ep_dir / "work" / "timings"
    inbox = ep_dir / "input" / lang
    audio_path = timings_dir / f"audio_{lang}_full.wav"
    align_path = timings_dir / f"alignment_{lang}.json"

    if not audio_path.exists():
        print(f"ERROR: {audio_path} не найден", file=sys.stderr)
        return 1

    txt_chunks = sorted(p for p in inbox.glob("*.txt") if re.fullmatch(r"\d+(?:_\d+)*", p.stem))
    if not txt_chunks:
        print(f"ERROR: нет NN.txt в {inbox}", file=sys.stderr)
        return 1

    import nltk
    for r in ("tokenizers/punkt_tab", "tokenizers/punkt"):
        try:
            nltk.data.find(r)
        except LookupError:
            nltk.download(r.split("/")[-1], quiet=True)
    from nltk.tokenize import sent_tokenize

    full_text = "\n\n".join(p.read_text(encoding="utf-8").strip() for p in txt_chunks)
    nltk_lang = NLTK_LANG_MAP.get(lang, "english")
    try:
        sentences = [s.strip() for s in sent_tokenize(full_text, language=nltk_lang) if s.strip()]
    except LookupError:
        _log(f"WARN: nltk не имеет {nltk_lang} → fallback english")
        sentences = [s.strip() for s in sent_tokenize(full_text, language="english") if s.strip()]
    _log(f"sentences: {len(sentences)}")

    flat: list[tuple[str, int, str]] = []
    for sid, sent in enumerate(sentences):
        for w in sent.split():
            parts = normalize_for_mms(w)
            for n in parts:
                flat.append((n, sid, w))
    _log(f"words total: {len(flat)} (split hyphenated)")
    words_norm = [t[0] for t in flat]

    import torch
    import torchaudio
    from torchaudio.pipelines import MMS_FA as bundle

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"loading MMS_FA pipeline (device={device})")
    t0 = time.time()
    model = bundle.get_model(with_star=False).to(device)
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()
    sr_target = bundle.sample_rate
    _log(f"  loaded in {time.time()-t0:.1f}s")

    _log(f"loading audio: {audio_path.name}")
    waveform, sr = torchaudio.load(str(audio_path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != sr_target:
        waveform = torchaudio.functional.resample(waveform, sr, sr_target)
    total_samples = waveform.shape[1]
    total_dur = total_samples / sr_target
    _log(f"  audio: {total_dur:.2f}s")

    # Encoder forward — disjoint chunks для VRAM
    chunk_samples = int(args.encoder_chunk_sec * sr_target)
    emissions_cpu = []
    n_chunks = (total_samples + chunk_samples - 1) // chunk_samples
    t0 = time.time()
    for ci in range(n_chunks):
        start = ci * chunk_samples
        end = min(start + chunk_samples, total_samples)
        chunk = waveform[:, start:end].to(device)
        with torch.inference_mode():
            em, _ = model(chunk)
        emissions_cpu.append(em.cpu())
        if (ci + 1) % 10 == 0 or ci == n_chunks - 1:
            _log(f"  encoder chunk {ci+1}/{n_chunks}, elapsed {time.time()-t0:.1f}s")
    full_emission = torch.cat(emissions_cpu, dim=1)
    del emissions_cpu
    _log(f"full emission: {full_emission.shape}")

    _log(f"tokenizing {len(words_norm)} words...")
    tokens = tokenizer(words_norm)

    _log("forced-align на full emission...")
    t0 = time.time()
    try:
        emission_dev = full_emission[0].to(device)
        token_spans = aligner(emission_dev, tokens)
    except torch.cuda.OutOfMemoryError:
        _log("OOM на GPU, fallback на CPU")
        token_spans = aligner(full_emission[0], tokens)
    _log(f"  done in {time.time()-t0:.1f}s")

    emission_frames = full_emission.shape[1]
    sec_per_frame = total_dur / emission_frames

    n_anchored = 0
    by_sent: dict[int, list[dict]] = {}
    for wi, (norm, sid, orig) in enumerate(flat):
        spans = token_spans[wi] if wi < len(token_spans) else []
        if spans:
            t_start = spans[0].start * sec_per_frame
            t_end = spans[-1].end * sec_per_frame
            score = sum(cs.score for cs in spans) / len(spans)
            anchored = score > 0.01
            if anchored:
                n_anchored += 1
        else:
            t_start = 0.0
            t_end = 0.0
            score = 0.0
            anchored = False
        by_sent.setdefault(sid, []).append({
            "word": orig,
            "start": round(t_start, 3),
            "end": round(t_end, 3),
            "score": round(float(score), 4),
            "anchored": anchored,
        })

    segments = []
    for sid in sorted(by_sent.keys()):
        words = by_sent[sid]
        anch = [w for w in words if w["anchored"]]
        if anch:
            seg_start = anch[0]["start"]
            seg_end = anch[-1]["end"]
        else:
            seg_start = words[0]["start"] if words else 0
            seg_end = words[-1]["end"] if words else 0
        segments.append({
            "sentence_index": sid,
            "text": sentences[sid].strip(),
            "start": round(seg_start, 3),
            "end": round(seg_end, 3),
            "words": words,
        })

    coverage = round(100 * n_anchored / max(len(flat), 1), 2)
    _log(f"FINAL coverage: {coverage}% ({n_anchored}/{len(flat)})")

    out_doc = {
        "language": lang,
        "audio_path": str(audio_path),
        "total_duration_sec": round(total_dur, 3),
        "model": "torchaudio.pipelines.MMS_FA (full-audio forced-align, v2 generic)",
        "method": "mms_fa_full_audio_forced_align_v2",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "text_word_count": len(flat),
        "polish_text_word_count": len(flat),
        "aligned_word_count": n_anchored,
        "alignment_coverage_pct": coverage,
        "segments": segments,
    }

    # Backup
    if align_path.exists():
        bak = align_path.with_suffix(f".json.bak_pre_v2_{int(time.time())}")
        shutil.copy2(align_path, bak)
        _log(f"backup: {bak.name}")

    tmp = align_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(align_path)
    _log(f"saved: {align_path}")
    print(f"\n=== V2 DONE === Coverage: {coverage}% ({n_anchored}/{len(flat)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
