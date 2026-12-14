"""Predict emotion on static images (for quick checks without the webcam).

Usage:
    python predecir.py foto.jpg
    python predecir.py trampa/*.jpg
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import cv2
import keras
import numpy as np

from emociones import CLASES_MODELO, ETIQUETAS_ES, IMAGE_SIZE


def elegir_modelo(explicit: pathlib.Path | None) -> pathlib.Path:
    if explicit is not None:
        if not explicit.exists():
            raise SystemExit(f"No existe el modelo: {explicit}")
        return explicit
    candidatos = sorted(pathlib.Path("modelos").glob("*.keras"))
    if len(candidatos) != 1:
        raise SystemExit(
            f"Hay {len(candidatos)} modelos en modelos/. "
            "Indica uno con --modelo ruta/al/modelo.keras"
        )
    return candidatos[0]


def preprocess_cara(gray_face: np.ndarray) -> np.ndarray:
    face = cv2.resize(gray_face, IMAGE_SIZE)
    face = face.astype("float32")
    return np.expand_dims(np.expand_dims(face, axis=-1), axis=0)


def mayor_cara(gray: np.ndarray) -> np.ndarray:
    cascade = pathlib.Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade))
    caras = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(40, 40))
    if len(caras) == 0:
        return gray
    x, y, w, h = max(caras, key=lambda c: c[2] * c[3])
    return gray[y : y + h, x : x + w]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("imagenes", nargs="+")
    parser.add_argument("--modelo", type=pathlib.Path, default=None)
    args = parser.parse_args()

    modelo = keras.models.load_model(elegir_modelo(args.modelo))

    for ruta in args.imagenes:
        path = pathlib.Path(ruta)
        bgr = cv2.imread(str(path))
        if bgr is None:
            print(f"{path}: no se pudo leer", file=sys.stderr)
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        roi = mayor_cara(gray)
        probs = modelo.predict(preprocess_cara(roi), verbose=0)[0]
        idx = int(np.argmax(probs))
        emocion = CLASES_MODELO[idx]
        print(
            f"{path.name}: {ETIQUETAS_ES[emocion]} ({emocion}) "
            f"{100 * float(probs[idx]):.1f}%"
        )


if __name__ == "__main__":
    main()
