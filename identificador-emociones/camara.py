"""Live emotion detection from the laptop webcam (OpenCV window).

Usage:
    python camara.py
    python camara.py --modelo modelos/cnn_emociones.keras
    python camara.py --camara 1

Press `q` to quit.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import pathlib
import sys

# Quiet TensorFlow CUDA / oneDNN spam before importing TF/Keras.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import keras
import numpy as np

from caritas import dibujar_carita
from emociones import EMOCIONES, ETIQUETAS_ES, IMAGE_SIZE


def elegir_modelo(explicit: pathlib.Path | None) -> pathlib.Path:
    if explicit is not None:
        if not explicit.exists():
            raise SystemExit(f"No existe el modelo: {explicit}")
        return explicit
    candidatos = sorted(pathlib.Path("modelos").glob("*.keras"))
    if not candidatos:
        raise SystemExit(
            "No hay modelos en modelos/. Entrena primero:\n"
            "  python entrenar.py"
        )
    if len(candidatos) > 1:
        print(f"Usando {candidatos[0]} (hay {len(candidatos)} modelos).", file=sys.stderr)
    return candidatos[0]


def preprocess_cara(gray_face: np.ndarray) -> np.ndarray:
    """Resize + contrast normalize; returns batch (1, 48, 48, 1) float32."""
    face = cv2.resize(gray_face, IMAGE_SIZE)
    face = cv2.equalizeHist(face)
    face = face.astype("float32")
    return np.expand_dims(np.expand_dims(face, axis=-1), axis=0)


def roi_con_margen(gray: np.ndarray, x: int, y: int, w: int, h: int, margen: float = 0.2) -> np.ndarray:
    """Expand Haar box a bit — tight crops hurt FER models."""
    dx = int(w * margen)
    dy = int(h * margen)
    x0 = max(0, x - dx)
    y0 = max(0, y - dy)
    x1 = min(gray.shape[1], x + w + dx)
    y1 = min(gray.shape[0], y + h + dy)
    return gray[y0:y1, x0:x1]


def _probar_indice(indice: int) -> cv2.VideoCapture | None:
    """Open index only if it can actually read a frame (skips IR/metadata nodes)."""
    # Silence OpenCV warnings while probing dead /dev/video nodes.
    with open(os.devnull, "w") as devnull, contextlib.redirect_stderr(devnull):
        cap = cv2.VideoCapture(indice, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            return None
        ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return None
    return cap


def abrir_camara(preferida: int | None) -> tuple[cv2.VideoCapture, int]:
    """Use --camara if given; otherwise scan for a working capture device."""
    if preferida is not None:
        cap = _probar_indice(preferida)
        if cap is None:
            raise SystemExit(
                f"No se pudo abrir la cámara {preferida} (o no entrega frames). "
                "Prueba sin --camara para autodetectar, o otro índice."
            )
        return cap, preferida

    # Prefer 1 first: on many laptops video0 is a non-capture node.
    orden = [1, 0, *range(2, 10)]
    vistos: set[int] = set()
    for indice in orden:
        if indice in vistos or not pathlib.Path(f"/dev/video{indice}").exists():
            continue
        vistos.add(indice)
        cap = _probar_indice(indice)
        if cap is not None:
            return cap, indice

    raise SystemExit(
        "No hay ninguna cámara usable. Revisa permisos (grupo `video`), "
        "cierra Zoom/Meet/Cheese, y prueba: python camara.py --camara 1"
    )


def predecir_rapido(modelo: keras.Model, batch: np.ndarray) -> np.ndarray:
    """Avoid modelo.predict() — its Dataset wrapper is too slow per webcam frame."""
    out = modelo(batch, training=False)
    return np.asarray(out[0])


class SuavizadoEmocion:
    """EMA over class probs so the label does not flicker every frame."""

    def __init__(self, num_clases: int, alpha: float = 0.35) -> None:
        self.alpha = alpha
        self.probs: np.ndarray | None = None
        self.num_clases = num_clases

    def update(self, probs: np.ndarray) -> np.ndarray:
        if self.probs is None:
            self.probs = probs.astype(np.float32)
        else:
            self.probs = self.alpha * probs + (1.0 - self.alpha) * self.probs
        return self.probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Webcam: emociones en vivo")
    parser.add_argument("--modelo", type=pathlib.Path, default=None)
    parser.add_argument(
        "--camara",
        type=int,
        default=None,
        help="Índice de cámara (default: autodetectar)",
    )
    parser.add_argument(
        "--confianza",
        type=float,
        default=0.45,
        help="Umbral mínimo sobre la probabilidad suavizada",
    )
    parser.add_argument(
        "--cada",
        type=int,
        default=3,
        help="Inferir cada N frames (más alto = más estable/fluido en CPU)",
    )
    args = parser.parse_args()

    ruta = elegir_modelo(args.modelo)
    modelo = keras.models.load_model(ruta)
    # Warm up graph once (first call is slow).
    predecir_rapido(modelo, np.zeros((1, *IMAGE_SIZE, 1), dtype=np.float32))

    cascade_path = pathlib.Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise SystemExit(f"No se pudo cargar el Haar cascade: {cascade_path}")

    cap, indice = abrir_camara(args.camara)
    print(
        f"Cámara lista (índice {indice}). Pulsa `q` para salir.\n"
        "Tip: buena luz frontal + cara grande en el cuadro ayuda mucho "
        f"(modelo ~55% val; umbral={args.confianza})."
    )

    suavizado = SuavizadoEmocion(len(EMOCIONES))
    emocion_mostrada = "neutral"
    conf_mostrada = 0.0
    frame_i = 0
    ultima_caja: tuple[int, int, int, int] | None = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("No se pudo leer un frame de la cámara.", file=sys.stderr)
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            caras = detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=6, minSize=(80, 80)
            )

            if len(caras) > 0:
                # Largest face only — multi-face spam makes labels jump.
                x, y, w, h = max(caras, key=lambda c: c[2] * c[3])
                ultima_caja = (x, y, w, h)

                if frame_i % max(1, args.cada) == 0:
                    roi = roi_con_margen(gray, x, y, w, h)
                    if roi.size > 0:
                        probs = predecir_rapido(modelo, preprocess_cara(roi))
                        suaves = suavizado.update(probs)
                        idx = int(np.argmax(suaves))
                        conf_mostrada = float(suaves[idx])
                        emocion_mostrada = (
                            EMOCIONES[idx] if conf_mostrada >= args.confianza else "neutral"
                        )

            if ultima_caja is not None:
                x, y, w, h = ultima_caja
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 255), 2)
                dibujar_carita(frame, x, y, w, h, emocion_mostrada)
                etiqueta = f"{ETIQUETAS_ES.get(emocion_mostrada, emocion_mostrada)} {conf_mostrada:.0%}"
                cv2.putText(
                    frame,
                    etiqueta,
                    (x, max(24, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 200, 255),
                    2,
                    cv2.LINE_AA,
                )

            frame_i += 1
            cv2.imshow("Identificador de emociones", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("\nCerrado.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
