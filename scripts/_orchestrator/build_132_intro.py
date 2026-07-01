#!/usr/bin/env python3
"""Сборка ВСТУПЛЕНИЯ для эпизода 132 (история для сна).

⚠ ОТДЕЛЬНЫЙ режим (132). Не трогает прочие сборки.
Вступление ~1.5 мин: немые стоковые нарезки из input/Stock_warm_dawn/<категории>,
чередуются по кругу (round-robin категорий), приводятся к 1920×1080/30fps, на все
накладывается ЕДИНЫЙ ТЁПЛЫЙ фильтр (поднять тени → не тёмный/не удручающий,
тёплый тон, выровнять по свету), между клипами — классический кроссфейд (xfade fade).
Звук НЕ добавляется (накладывается на финальной склейке: фон 01.mp4 + озвучка).

CLI:
  python build_132_intro.py --lang ru [--dur 90] [--clip 10] [--xfade 1.5] [--seed 0]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(r"E:\video-decompose")
EP_DIR = PROJECT_ROOT / "skazki" / "132"
STOCK_DIR = EP_DIR / "input" / "Stock_warm_dawn"

# Единый тёплый фильтр (подобран по пробам forest/lake/field): поднять тени и гамму
# (тёмный закат-озеро перестаёт быть «удручающим»), мягкий film-контраст, тёплый сдвиг.
WARM = ("eq=brightness=0.03:contrast=1.05:saturation=1.12:gamma=1.10,"
        "colorbalance=rm=0.06:gm=0.01:bm=-0.06:rs=0.05:bs=-0.05,"
        "curves=all='0/0.04 0.5/0.56 1/0.97'")

W, H, FPS = 1920, 1080, 30


def _probe_dur(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=noprint_wrappers=1:nokey=1", str(p)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="ru")
    ap.add_argument("--dur", type=float, default=90.0, help="целевая длина вступления, сек")
    ap.add_argument("--clip", type=float, default=10.0, help="длина одного клипа, сек")
    ap.add_argument("--xfade", type=float, default=1.5, help="длительность кроссфейда, сек")
    ap.add_argument("--offset", type=float, default=1.5, help="отступ от начала стока, сек")
    ap.add_argument("--seed", type=int, default=0, help="сдвиг очередности (меняет порядок между сборками)")
    ap.add_argument("--exclude", default="", help="CSV подстрок имён файлов (ID), которые НЕ брать "
                    "по возможности — чтобы вступление не повторяло ролики других языков")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    clip, xf = args.clip, args.xfade
    # N клипов под целевую длину: dur = clip + (N-1)*(clip-xf)
    n = max(2, round((args.dur - clip) / (clip - xf)) + 1)

    # Категории по порядку; в каждой — файлы достаточной длины (clip+offset+запас).
    cats = sorted([d for d in STOCK_DIR.iterdir() if d.is_dir()])
    min_len = args.offset + 3.5  # мин клип 3с → в пул входят и короткие файлы (больше уникальных)
    excl = [e.strip() for e in args.exclude.split(",") if e.strip()]
    def _is_excl(p: Path) -> bool:
        return any(e in p.name for e in excl)
    pool: dict[str, list[Path]] = {}
    for d in cats:
        files = sorted(f for f in d.iterdir() if f.suffix.lower() == ".mp4" and _probe_dur(f) >= min_len)
        # псевдо-перемешивание порядка внутри категории (детерминир. от seed, без random)
        if files:
            k = args.seed % len(files)
            files = files[k:] + files[:k]
        # НЕ-исключённые впереди (берутся первыми); исключённые в хвост (добор, если не хватает)
        files = [f for f in files if not _is_excl(f)] + [f for f in files if _is_excl(f)]
        pool[d.name] = files
    # Исключаем категории с <2 пригодными файлами (напр. drone_forest = 1 файл):
    # иначе один ролик повторился бы во вступлении.
    cat_names = [c.name for c in cats if len(pool.get(c.name, [])) >= 2]
    if not cat_names:
        print("ERROR: нет подходящих стоков (длина >= min_len)", file=sys.stderr)
        return 1

    # Round-robin категорий; набираем клипы ПОКА накопленная длина < dur.
    # Длина клипа = min(clip, длина_файла − offset) → используем и короткие файлы
    # (больше уникальных роликов для непересечения между языками).
    idx = {c: 0 for c in cat_names}
    chosen: list[Path] = []
    clip_lens: list[float] = []
    acc = 0.0
    ci = args.seed % len(cat_names)
    guard = 0
    while acc < args.dur and len(chosen) < 60 and guard < 400:
        guard += 1
        c = cat_names[ci % len(cat_names)]
        f = pool[c][idx[c] % len(pool[c])]
        idx[c] += 1
        ci += 1
        cl = min(clip, _probe_dur(f) - args.offset - 0.2)
        if cl < 3.0:
            continue
        chosen.append(f)
        clip_lens.append(round(cl, 3))
        acc += cl if len(chosen) == 1 else (cl - xf)
    print(f"клипов: {len(chosen)} | категории: {cat_names} | clip<={clip}s xfade={xf}s | длит~{acc:.1f}s")
    for i, f in enumerate(chosen):
        print(f"  [{i}] {f.parent.name}/{f.name} ({clip_lens[i]:.1f}s)")

    # Построение filtergraph: нормализация каждого клипа + цепочка xfade.
    inputs: list[str] = []
    for i, f in enumerate(chosen):
        inputs += ["-ss", f"{args.offset}", "-t", f"{clip_lens[i]}", "-i", str(f)]
    fc = []
    for i in range(len(chosen)):
        fc.append(
            f"[{i}:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
            f"crop={W}:{H},fps={FPS},setsar=1,format=yuv420p,{WARM},"
            f"trim=0:{clip_lens[i]},setpts=PTS-STARTPTS[v{i}]"
        )
    # xfade цепочка с ПЕРЕМЕННЫМИ длинами: off_k = off_{k-1} + clip_lens[k-1] - xf
    prev = "v0"
    off = 0.0
    for k in range(1, len(chosen)):
        off += clip_lens[k - 1] - xf
        out = f"x{k}"
        fc.append(f"[{prev}][v{k}]xfade=transition=fade:duration={xf}:offset={off:.3f}[{out}]")
        prev = out
    filtergraph = ";".join(fc)
    total = clip_lens[0] + sum(cl - xf for cl in clip_lens[1:])

    out_path = Path(args.output) if args.output else EP_DIR / "work" / f"intro_{args.lang}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-y", *inputs,
           "-filter_complex", filtergraph, "-map", f"[{prev}]",
           "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20",
           "-pix_fmt", "yuv420p", "-r", str(FPS), "-an", str(out_path)]
    print(f"рендер вступления → {out_path.name} (ожид ~{total:.1f}s)", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(f"ERROR ffmpeg:\n{r.stderr[-1500:]}", file=sys.stderr)
        return 2
    print(f"ГОТОВО: {out_path}  ({_probe_dur(out_path):.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
