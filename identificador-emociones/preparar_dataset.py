"""Download/convert FER-2013 CSV into data/train|test/<emotion>/ folders.

If data/_download/fer2013/fer2013.csv is missing, extracts it from
data/_download/FER2013.zip (Hugging Face mirror of the competition archive).
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
import tarfile
import zipfile

import numpy as np
from PIL import Image

from emociones import EMOCIONES

# Official FER-2013 integer labels (not alphabetical).
CSV_A_EMOCION = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral",
}


def asegurar_csv(download_dir: pathlib.Path) -> pathlib.Path:
    csv_path = download_dir / "fer2013" / "fer2013.csv"
    if csv_path.exists():
        return csv_path

    zip_path = download_dir / "FER2013.zip"
    tar_path = download_dir / "fer2013.tar.gz"
    if not tar_path.exists():
        if not zip_path.exists():
            raise SystemExit(
                f"Falta {zip_path}. Descarga el mirror o corre el script de descarga."
            )
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract("fer2013.tar.gz", download_dir)

    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(download_dir)

    if not csv_path.exists():
        raise SystemExit(f"No apareció {csv_path} tras extraer el archive.")
    return csv_path


def fila_a_imagen(pixels: str) -> Image.Image:
    arr = np.fromstring(pixels, sep=" ", dtype=np.uint8)
    if arr.size != 48 * 48:
        raise ValueError(f"Se esperaban 2304 píxeles, llegaron {arr.size}")
    return Image.fromarray(arr.reshape(48, 48), mode="L")


def convertir(csv_path: pathlib.Path, data_dir: pathlib.Path) -> None:
    for split in ("train", "test"):
        for emo in EMOCIONES:
            (data_dir / split / emo).mkdir(parents=True, exist_ok=True)

    contadores = {("train", e): 0 for e in EMOCIONES}
    contadores.update({("test", e): 0 for e in EMOCIONES})

    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            emocion = CSV_A_EMOCION[int(row["emotion"])]
            usage = row["Usage"]
            split = "train" if usage == "Training" else "test"
            img = fila_a_imagen(row["pixels"])
            contadores[(split, emocion)] += 1
            n = contadores[(split, emocion)]
            out = data_dir / split / emocion / f"{emocion}_{n:05d}.png"
            img.save(out)
            if (i + 1) % 5000 == 0:
                print(f"  … {i + 1} filas convertidas")

    print("Listo.")
    for split in ("train", "test"):
        total = sum(contadores[(split, e)] for e in EMOCIONES)
        detalle = ", ".join(f"{e}={contadores[(split, e)]}" for e in EMOCIONES)
        print(f"  {split}: {total} imágenes ({detalle})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Organiza FER-2013 en carpetas")
    parser.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    parser.add_argument(
        "--download-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/_download"),
    )
    args = parser.parse_args()

    # Refuse to overwrite a complete layout silently
    train = args.data / "train"
    if train.is_dir() and any(train.iterdir()):
        print(f"Ya existe {train}. No se regenera. Bórralo si quieres reconvertir.")
        # Still verify emotion folders exist
        faltan = [e for e in EMOCIONES if not (train / e).is_dir()]
        if faltan:
            print(f"Faltan carpetas en train: {faltan}", file=sys.stderr)
            raise SystemExit(1)
        return

    args.download_dir.mkdir(parents=True, exist_ok=True)
    csv_path = asegurar_csv(args.download_dir)
    print(f"Convirtiendo {csv_path} → {args.data}/{{train,test}}/…")
    convertir(csv_path, args.data)


if __name__ == "__main__":
    main()
