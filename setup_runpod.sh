#!/usr/bin/env bash
# Развёртывание конвейера локализации (фон+субтитры) на RunPod-поде.
# Запускать ИЗ каталога репозитория, склонированного в /workspace/video-decompose.
#   cd /workspace/video-decompose && bash setup_runpod.sh
set -e
ROOT=/workspace/video-decompose
cd "$ROOT"

echo "=== [1/5] ffmpeg со статической сборкой (гарантированно с h264_nvenc) ==="
if ! ffmpeg -hide_banner -encoders 2>/dev/null | grep -q h264_nvenc; then
  cd /tmp
  wget -q https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz
  tar xf ffmpeg-master-latest-linux64-gpl.tar.xz
  cp ffmpeg-master-latest-linux64-gpl/bin/ffmpeg  /usr/local/bin/
  cp ffmpeg-master-latest-linux64-gpl/bin/ffprobe /usr/local/bin/
  cd "$ROOT"
fi
ffmpeg -hide_banner -encoders 2>/dev/null | grep -q h264_nvenc \
  && echo "  ✓ h264_nvenc доступен" || { echo "  ✗ NVENC НЕ найден — проверь GPU/драйвер"; }

echo "=== [2/5] Python-зависимости (torch/CUDA уже в образе) ==="
pip install -q --no-input faster-whisper whisperx torchaudio nltk soundfile

echo "=== [3/5] NLTK данные (токенизаторы предложений) ==="
python - <<'PY'
import nltk
for r in ("punkt", "punkt_tab"):
    try: nltk.download(r, quiet=True)
    except Exception as e: print("nltk", r, e)
print("nltk OK")
PY

echo "=== [4/5] Патч путей Windows → Linux во всех скриптах ==="
find "$ROOT/scripts" -name '*.py' -exec sed -i 's|E:\\video-decompose|/workspace/video-decompose|g' {} +
echo "  PROJECT_ROOT → $ROOT"

echo "=== [5/5] Claude Code CLI ==="
if ! command -v claude >/dev/null 2>&1; then
  curl -fsSL https://claude.ai/install.sh | bash || npm install -g @anthropic-ai/claude-code || \
    echo "  ! поставь Claude Code вручную (https://docs.claude.com/claude-code)"
fi

echo ""
echo "=== ПРОВЕРКА GPU ==="
python -c "import torch; print('  CUDA:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'нет GPU')"
echo ""
echo "=== SETUP DONE ==="
echo "Дальше: залей данные в $ROOT/skazki/<EP>/ (input/<lang>/ + fon.mp4), запусти 'claude', см. README_POD.md"
