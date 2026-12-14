#!/usr/bin/env bash
# Downloads the FER-2013 competition archive (HF mirror) and converts it
# into data/train|test/<emotion>/ PNG folders.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/_download
ZIP="data/_download/FER2013.zip"
URL="https://huggingface.co/datasets/huantran2004/FER2013/resolve/main/FER2013.zip"

if [[ ! -f "$ZIP" ]]; then
  echo "Descargando FER-2013 (~286 MB)…"
  curl -L --fail -o "$ZIP" "$URL"
else
  echo "Ya existe $ZIP"
fi

python3 preparar_dataset.py
echo "Dataset listo en data/train y data/test"
