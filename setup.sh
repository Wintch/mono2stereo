#!/usr/bin/env bash
# Bootstrap del pipeline stereo3d en una maquina nueva.
# Uso:  bash setup.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
die() { printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- requisitos
say "Verificando requisitos"

command -v python3 >/dev/null || die "falta python3"
PYV=$(python3 -c 'import sys;print("%d.%d"%sys.version_info[:2])')
python3 -c 'import sys; sys.exit(0 if (3,9)<=sys.version_info[:2]<=(3,13) else 1)' \
  || die "python $PYV fuera de rango; torch 2.6.0+cu124 trae wheels para 3.9-3.13"
echo "  python      $PYV  ok"

command -v ffmpeg  >/dev/null || die "falta ffmpeg  (apt install ffmpeg)"
command -v ffprobe >/dev/null || die "falta ffprobe (viene con ffmpeg)"
echo "  ffmpeg      $(ffmpeg -version | head -1 | cut -d' ' -f3)  ok"

if command -v nvidia-smi >/dev/null; then
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  echo "  gpu         $GPU, ${VRAM} MiB, driver $DRV"
  # cu124 necesita driver >= 525.60
  if [ "${DRV%%.*}" -lt 525 ]; then
    die "driver $DRV demasiado viejo para CUDA 12.4 (hace falta >= 525)"
  fi
  if [ "$VRAM" -lt 4000 ]; then
    echo "  [!] menos de 4 GB de VRAM: usa --model small y --width 720"
  fi
  CUDA_OK=1
else
  echo "  [!] sin nvidia-smi: se instalara torch CPU."
  if lsmod 2>/dev/null | grep -q '^nouveau'; then
    echo "      Detectado el driver libre nouveau. Nouveau NO expone CUDA; no"
    echo "      alcanza con instalar torch+cu124, hace falta el driver propietario."
    echo "      Ver la seccion 'Rendimiento sin CUDA' en NOTES.md."
  fi
  echo "      En CPU esto corre ~20-30x mas lento. Usa --model small y --width 720."
  CUDA_OK=0
fi

# ---------------------------------------------------------------- entorno
say "Creando .venv"
python3 -m venv .venv
PIP=".venv/bin/pip"
$PIP install -q --upgrade pip

say "Instalando torch (esto baja ~2.9 GB, tarda)"
if [ "$CUDA_OK" = "1" ]; then
  # El indice cu124 se usa SOLO aca y SIN --extra-index-url, a proposito:
  # si pip puede ver PyPI se trae torch>=2.13 con librerias CUDA 13 que
  # requieren driver >= 580 y revientan al inicializar el contexto.
  $PIP install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu124 \
    torch==2.6.0+cu124 torchvision==0.21.0+cu124
else
  # Pinneado igual que la rama CUDA y por el mismo motivo: sin version fija pip
  # se trae el torch mas nuevo, y este proyecto ya se comio una vez el problema
  # de que la resolucion automatica rompa el entorno. 2.6.0 tiene wheels cpu
  # para python 3.13 y empareja con torchvision 0.21.0.
  $PIP install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0 torchvision==0.21.0
fi

say "Instalando el resto"
$PIP install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------- pesos
say "Verificando pesos"
# stereo3d.py busca ./models/Depth-Anything-V2-<Size>-hf/ y usa esos archivos
# directamente. Son archivos planos a proposito: la cache de Hugging Face usa
# symlinks relativos que 7z se niega a extraer ("Dangerous link path").
FOUND=0
for d in models/Depth-Anything-V2-*-hf; do
  if [ -f "$d/config.json" ] && [ -f "$d/model.safetensors" ]; then
    echo "  $(basename "$d")  $(du -h "$d/model.safetensors" | cut -f1)  ok"
    FOUND=1
  fi
done
[ "$FOUND" = "1" ] || echo "  (sin pesos locales: se descargaran de Hugging Face en la 1ra corrida)"

# ---------------------------------------------------------------- self-test
say "Self-test"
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
    print("  [!] sin CUDA: stereo3d.py corre igual pero muy lento")
PY

say "Listo"
cat <<'EOF'
Probalo con 20 frames antes de procesar entero:

  .venv/bin/python stereo3d.py TU_VIDEO.mp4 --format anaglyph --frames 20

Y despues la corrida real:

  .venv/bin/python stereo3d.py TU_VIDEO.mp4 --format sbs-half

Leé NOTES.md para los parametros y las limitaciones conocidas.
EOF
