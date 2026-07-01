# Конвейер локализации видео на RunPod — инструкция для агента

Ты — Claude Code на RunPod-поде (GPU: RTX 4000 Ada, NVENC + CUDA). Здесь собираются
локализованные видео из ГОТОВОГО фонового видео + отдельной озвучки + прожига субтитров
(режим «фон+субтитры», отработан на эпизодах 129/130/131). Все комментарии/ответы — на русском.

## Развёртывание (один раз)
```bash
cd /workspace/video-decompose        # сюда склонирован этот репозиторий (scripts/)
bash setup_runpod.sh                 # ffmpeg-nvenc + зависимости + патч путей + Claude Code
```
setup патчит `PROJECT_ROOT` в скриптах на `/workspace/video-decompose`.

## Данные (залить вручную, НЕ в git)
Разложить так (пример эпизод 133):
```
/workspace/video-decompose/skazki/133/
  fon.mp4                      # фоновое видео (со звуком); можно и в input/
  input/ru/ 01.txt 02.txt 133-01-ru.mp4 133-02-ru.mp4   # тексты (NN.txt или NN_NN.txt) + озвучка (mp4/mp3)
  input/ro/ ...                # аналогично на каждый язык
```

## Сборка ОДНОГО языка
```bash
cd /workspace/video-decompose
python scripts/_orchestrator/build_129_bg_subs.py \
  --episode 133 --lang ru --project skazki \
  --denoise strong --min-coverage 99.5
```
Скрипт сам: concat озвучки → wav → ВЫРАВНИВАНИЕ → SRT → микс(фон денойз + озвучка) →
обрезка фона на конце озвучки + 2с затухание → прожиг субтитров → `output/<lang>/<EP>_<lang>_v2.mp4`.

### Выравнивание — какой метод по языку (КРИТИЧНО)
- **RU** (кириллица): скрипт сам зовёт `align_ru_known_text.py` (whisperx wav2vec2-ru). MMS кириллицу НЕ умеет.
- **RO/PL/SQ/DE/IT** (латиница): MMS `force_align_mms_fullaudio_v2.py` (скрипт зовёт сам), флаг `--encoder-chunk-sec 300` (меньше стыков → выше coverage).
- Порог coverage: `--min-coverage 99.5` (для sq можно 99.0 — албанский слабее).

### Звук
- Денойз ТОЛЬКО дорожки фона (`--denoise strong|soft|light|none`); озвучку не трогаем.
  Для естественного фона (костёр/река/камин) — `light` (strong съедает такой звук).
- Фон тише голоса: `--bg-gain -8` (если фон уже тихий — можно 0; смотри уровни).
- Финал AAC 256k/48000 — озвучка не деградирует.

## ОБЯЗАТЕЛЬНО: проверять СИНХРОН транскрипцией
`coverage` НЕ гарантирует синхрон. После сборки бери 3-4 точки, транскрибируй кусок
финала faster-whisper и сверяй с SRT (искать РЕДКОЕ слово, не частое):
```bash
ffmpeg -y -ss 600 -t 6 -i output/ru/133_ru_v2.mp4 -map 0:a -ac 1 -ar 16000 /tmp/chk.wav
python -c "from faster_whisper import WhisperModel; m=WhisperModel('large-v3',device='cuda',compute_type='float16'); \
print(' '.join(w.word for s in m.transcribe('/tmp/chk.wav',language='ru')[0] for w in s.words))"
```
Если субтитры уплыли — для этого языка переключись на другой метод выравнивания
(whisperx уплывает на паузах; MMS держит короткие, но на длинном 60+ мин может уплыть →
тогда ASR-привязка `align_ru_asr.py --lang <L>`, если whisper хорош для языка).

## Также доступно (режим «история для сна», эп.132)
`build_132_intro.py` (вступление из стоков + тёплый фильтр) + `build_132_full.py`
(вступление → бесшовная boomerang-петля фона + озвучка + субтитры). См. их `--help`.

## Проверка железа
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
ffmpeg -hide_banner -encoders | grep h264_nvenc   # должно найтись
```

Работай как обычно: собрал язык → проверил (длит/drift/синхрон/звук кадром) → следующий.
