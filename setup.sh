#!/usr/bin/env bash
# Bootstrap the stereo3d pipeline on a new machine.
# Usage:  bash setup.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
die() { printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- requirements
say "Checking requirements"

command -v python3 >/dev/null || die "python3 not found"
PYV=$(python3 -c 'import sys;print("%d.%d"%sys.version_info[:2])')
# 3.11 is the floor of the pinned numpy, 3.13 the ceiling of the pinned torch.
python3 -c 'import sys; sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,13) else 1)' \
  || die "python $PYV out of range: the pinned packages need 3.11, 3.12 or 3.13"
python3 -c 'import ensurepip' 2>/dev/null || die "python3-venv not found (apt install python3-venv)"
echo "  python      $PYV  ok"

command -v ffmpeg  >/dev/null || die "ffmpeg not found  (apt install ffmpeg)"
command -v ffprobe >/dev/null || die "ffprobe not found (comes with ffmpeg)"
echo "  ffmpeg      $(ffmpeg -version | head -1 | cut -d' ' -f3)  ok"

if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  echo "  gpu         $GPU, ${VRAM} MiB, driver $DRV"
  # cu124 needs driver >= 525.60
  if [ "${DRV%%.*}" -lt 525 ]; then
    die "driver $DRV too old for CUDA 12.4 (needs >= 525)"
  fi
  if [ "$VRAM" -lt 4000 ]; then
    echo "  [!] less than 4 GB of VRAM: use --model small"
  fi
  CUDA_OK=1
else
  echo "  [!] nvidia-smi is missing or cannot reach the driver: installing CPU torch."
  if lsmod 2>/dev/null | grep -q '^nouveau'; then
    echo "      Detected the free nouveau driver. Nouveau does NOT expose CUDA; it's"
    echo "      not enough to install torch+cu124, you need the proprietary driver."
    echo "      Install it, reboot and run this script again to use the GPU."
  fi
  echo "      On CPU this runs ~20-30x slower. Use --model small and --width 720."
  CUDA_OK=0
fi

# ---------------------------------------------------------------- environment
say "Creating .venv"
python3 -m venv .venv
PIP=".venv/bin/pip"
$PIP install -q --upgrade pip

say "Installing torch (this downloads ~2.9 GB, takes a while)"
if [ "$CUDA_OK" = "1" ]; then
  # The cu124 index is used ONLY here and WITHOUT --extra-index-url, on purpose:
  # if pip can see PyPI it pulls in torch>=2.13 with CUDA 13 libraries that
  # require driver >= 580 and blow up when initializing the context.
  $PIP install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu124 \
    torch==2.6.0+cu124 torchvision==0.21.0+cu124
else
  # Pinned the same as the CUDA branch and for the same reason: without a fixed
  # version pip pulls the newest torch, and this project already got bitten
  # once by automatic resolution breaking the environment. 2.6.0 has cpu
  # wheels for python 3.13 and pairs with torchvision 0.21.0.
  $PIP install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0 torchvision==0.21.0
fi

say "Installing the rest"
$PIP install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------- weights
say "Checking weights"
# stereo3d.py looks for ./models/Depth-Anything-V2-<Size>-hf/ and uses those
# files directly. They're plain files on purpose: the Hugging Face cache uses
# relative symlinks that 7z refuses to extract ("Dangerous link path").
FOUND=0
for d in models/Depth-Anything-V2-*-hf; do
  if [ -f "$d/config.json" ] && [ -f "$d/model.safetensors" ]; then
    echo "  $(basename "$d")  $(du -h "$d/model.safetensors" | cut -f1)  ok"
    FOUND=1
  fi
done
[ "$FOUND" = "1" ] || echo "  (no local weights: will be downloaded from Hugging Face on first run)"

# ---------------------------------------------------------------- self-test
say "Self-test"
.venv/bin/python -m unittest discover -s tests \
  || echo "  [!] some video tests failed: see above, and try the 20-frame conversion below"
.venv/bin/python - <<'PY'
import torch, transformers, cv2, sys
print(f"  torch        {torch.__version__}")
print(f"  transformers {transformers.__version__}")
print(f"  opencv       {cv2.__version__}")
ok = torch.cuda.is_available()
print(f"  cuda         {ok}")
if ok:
    print(f"  gpu          {torch.cuda.get_device_name(0)}")
    x = torch.randn(512, 512, device="cuda")
    assert float((x @ x).sum()) == float((x @ x).sum())
    print("  matmul cuda  ok")
else:
    print("  [!] no CUDA: stereo3d.py still runs, just very slowly")
import stereo3d
print(f"  encoder      {'NVENC' if stereo3d.nvenc_works('h264_nvenc') else 'CPU (libx264), NVENC does not work here'}")
PY

say "Done"
cat <<'EOF'
Try it on 20 frames before processing a whole video:

  .venv/bin/python stereo3d.py YOUR_VIDEO.mp4 --format anaglyph --frames 20

Then the real run:

  .venv/bin/python stereo3d.py YOUR_VIDEO.mp4 --format sbs --width 1920

See README.md for the full parameter list, and docs/known-issues.md for known limitations.
EOF
