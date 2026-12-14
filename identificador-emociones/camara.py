"""Live emotion detection from the laptop webcam (OpenCV window).

Usage:
    python camara.py
    python camara.py --modelo modelos/cnn_emociones.keras
    python camara.py --camara 1

Press `q` to quit.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import os
import pathlib
import sys
import time
import urllib.request

# Quiet TensorFlow CUDA / oneDNN spam before importing TF/Keras.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import keras
import numpy as np

from caritas import Hud
from emociones import CLASES_MODELO, IMAGE_SIZE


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


def preprocess_cara(gray_face: np.ndarray, ecualizar: bool = False) -> np.ndarray:
    """Resize + batch; returns (1, 48, 48, 1) float32.

    Sin ecualizar por defecto, que es exactamente lo que ven `entrenar.py` y
    `predecir.py`: ecualizar acá le daba al modelo un histograma que nunca vio
    al entrenar (train/serve skew). `ecualizar=True` sirve para probar con luz
    muy despareja, a sabiendas de que se aparta del entrenamiento.
    """
    face = cv2.resize(gray_face, IMAGE_SIZE)
    if ecualizar:
        face = cv2.equalizeHist(face)
    face = face.astype("float32")
    return np.expand_dims(np.expand_dims(face, axis=-1), axis=0)


# Geometría de FER-2013 medida con YuNet sobre su propio test set (n=133):
# la caja de la cara ocupa ~82% del ancho y ~94% del alto de la imagen, y el
# centro de la cara cae en (0.52, 0.54) de la imagen. Recortar así es lo que
# hace comparables una foto del dataset y un frame de webcam.
FER_ANCHO_REL = 0.82
FER_ALTO_REL = 0.94
FER_CENTRO_X = 0.52
FER_CENTRO_Y = 0.54

# Media y desvío en escala de grises del test set de FER-2013 (n=300).
# La webcam típica entrega la cara bastante más oscura (~85 contra ~126).
FER_MEDIA = 126.5
FER_DESVIO = 55.2


def roi_fer(gray: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    """Recorte cuadrado con el encuadre de FER-2013 (frente y mentón incluidos)."""
    lado = int(round((w / FER_ANCHO_REL + h / FER_ALTO_REL) / 2))
    lado = max(lado, 8)
    cx = x + w / 2.0
    cy = y + h / 2.0
    x0 = int(round(cx - FER_CENTRO_X * lado))
    y0 = int(round(cy - FER_CENTRO_Y * lado))

    # Recorte válido dentro del cuadro y relleno replicando el borde para que el
    # recorte siga siendo cuadrado (si no, la cara se deforma al redimensionar).
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(gray.shape[1], x0 + lado), min(gray.shape[0], y0 + lado)
    roi = gray[y0c:y1c, x0c:x1c]
    if roi.size == 0:
        return roi
    return cv2.copyMakeBorder(
        roi,
        y0c - y0,
        (y0 + lado) - y1c,
        x0c - x0,
        (x0 + lado) - x1c,
        cv2.BORDER_REPLICATE,
    )


def normalizar_estadisticas(cara_gris: np.ndarray) -> np.ndarray:
    """Lleva la media/desvío de la cara a la del dataset.

    El modelo aprendió imágenes con media ~126 y desvío ~55. Un frame de webcam
    oscuro entra como una imagen que nunca vio; esto lo alinea sin ecualizar el
    histograma (que sí cambia la forma de la distribución).
    """
    media = float(cara_gris.mean())
    desvio = float(cara_gris.std())
    if desvio < 1e-3:
        return cara_gris
    escalada = (cara_gris.astype(np.float32) - media) * (FER_DESVIO / desvio) + FER_MEDIA
    return np.clip(escalada, 0, 255).astype(np.uint8)


# OpenCV capture backend and probe order depend on the OS. Forcing V4L2 on
# macOS fails outright ("backend is not available"), so every probe used to
# report "no usable camera" on a MacBook.
if sys.platform == "darwin":
    BACKEND_VIDEO = cv2.CAP_AVFOUNDATION
    # 0 is the built-in camera; 1+ covers Continuity Camera / iPhone.
    ORDEN_INDICES = [0, 1, 2]
else:
    BACKEND_VIDEO = cv2.CAP_V4L2
    # Prefer 1 first: on many laptops video0 is a non-capture node.
    ORDEN_INDICES = [1, 0, *range(2, 10)]


def _nodo_video_existe(indice: int) -> bool:
    """Linux exposes /dev/videoN; macOS has no such node, so never gate on it."""
    if sys.platform == "darwin":
        return True
    return pathlib.Path(f"/dev/video{indice}").exists()


def _probar_indice(indice: int) -> cv2.VideoCapture | None:
    """Open index only if it can actually read a frame (skips IR/metadata nodes)."""
    # Silence OpenCV warnings while probing dead /dev/video nodes.
    with open(os.devnull, "w") as devnull, contextlib.redirect_stderr(devnull):
        cap = cv2.VideoCapture(indice, BACKEND_VIDEO)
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

    vistos: set[int] = set()
    for indice in ORDEN_INDICES:
        if indice in vistos or not _nodo_video_existe(indice):
            continue
        vistos.add(indice)
        cap = _probar_indice(indice)
        if cap is not None:
            return cap, indice

    if sys.platform == "darwin":
        raise SystemExit(
            "No hay ninguna cámara usable. En macOS revisa Ajustes del Sistema › "
            "Privacidad y seguridad › Cámara, habilita la terminal desde la que "
            "corrés esto y volvé a intentar (el primer intento solo dispara el "
            "permiso). Cerrá Zoom/Meet si tienen la cámara tomada."
        )
    raise SystemExit(
        "No hay ninguna cámara usable. Revisa permisos (grupo `video`), "
        "cierra Zoom/Meet/Cheese, y prueba: python camara.py --camara 1"
    )


def predecir_rapido(modelo: keras.Model, batch: np.ndarray) -> np.ndarray:
    """Avoid modelo.predict() — its Dataset wrapper is too slow per webcam frame."""
    out = modelo(batch, training=False)
    return np.asarray(out[0])


class DecisorEmocion:
    """Etiqueta estable a partir de predicciones ruidosas frame a frame.

    Tres frenos contra el parpadeo y contra quedarse clavado en una emoción:

    1. promedio móvil de las últimas `ventana` predicciones (baja el ruido);
    2. histéresis: para *cambiar* de emoción la confianza debe superar
       `entrada`, pero para *mantenerla* alcanza con `salida`, así el borde
       no oscila entre dos clases parecidas;
    3. olvido: tras `olvido` frames seguidos sin cara se descarta el historial
       (si te vas y volvés con otra expresión, no arrastra la anterior).
    """

    def __init__(
        self,
        num_clases: int,
        ventana: int = 7,
        entrada: float = 0.40,
        salida: float = 0.22,
        olvido: int = 3,
    ) -> None:
        self.num_clases = num_clases
        self.ventana = max(1, ventana)
        self.entrada = entrada
        self.salida = min(salida, entrada)
        self.olvido = max(1, olvido)
        self.indice: int | None = None
        self.confianza: float = 0.0
        self._historial: collections.deque[np.ndarray] = collections.deque(
            maxlen=self.ventana
        )
        self._sin_cara = 0

    def reiniciar(self) -> None:
        self._historial.clear()
        self.indice = None
        self.confianza = 0.0
        self._sin_cara = 0

    def perder_cara(self) -> None:
        """Un frame sin detección; si se repite lo suficiente, se olvida todo."""
        self._sin_cara += 1
        if self._sin_cara >= self.olvido:
            self.reiniciar()

    def actualizar(self, probs: np.ndarray) -> tuple[int | None, float]:
        """Devuelve (índice de emoción o None si es indeciso, confianza)."""
        self._sin_cara = 0
        self._historial.append(np.asarray(probs, dtype=np.float32))
        media = np.mean(self._historial, axis=0)
        candidato = int(np.argmax(media))
        confianza = float(media[candidato])

        if self.indice is None:
            self.indice = candidato if confianza >= self.entrada else None
        elif candidato == self.indice:
            if confianza < self.salida:
                self.indice = None
        elif confianza >= self.entrada:
            self.indice = candidato

        if self.indice is None:
            self.confianza = confianza
        else:
            self.confianza = float(media[self.indice])
        return self.indice, self.confianza


RUTA_YUNET = pathlib.Path("modelos/face_detection_yunet_2023mar.onnx")
URL_YUNET = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


def _asegurar_yunet(descargar: bool) -> pathlib.Path | None:
    """Devuelve la ruta del modelo YuNet, bajándolo una vez si falta."""
    if RUTA_YUNET.exists():
        return RUTA_YUNET
    if not descargar:
        return None
    print(f"Bajando detector de caras YuNet a {RUTA_YUNET} (~230 KB)...", file=sys.stderr)
    try:
        RUTA_YUNET.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL_YUNET, timeout=20) as respuesta:
            datos = respuesta.read()
        RUTA_YUNET.write_bytes(datos)
        return RUTA_YUNET
    except Exception as error:  # sin red, proxy, etc.: se cae a Haar
        print(
            f"No se pudo bajar YuNet ({error}); se usa el Haar cascade.",
            file=sys.stderr,
        )
        return None


class DetectorCaras:
    """Caja de la cara más grande del cuadro.

    YuNet (DNN) es bastante más estable que Haar con poca luz o caras
    inclinadas; Haar queda como respaldo para cuando no hay modelo bajado.
    """

    def __init__(self, modo: str = "auto") -> None:
        self._yunet = None
        self._haar = None
        if modo in ("auto", "yunet"):
            ruta = _asegurar_yunet(descargar=(modo == "auto"))
            if ruta is None and modo == "yunet":
                raise SystemExit(
                    f"Falta el modelo YuNet: {RUTA_YUNET}. "
                    "Corré con --detector auto para bajarlo, o usá --detector haar."
                )
            if ruta is not None:
                self._yunet = cv2.FaceDetectorYN.create(
                    str(ruta), "", (320, 320), 0.6, 0.3, 5000
                )
        if self._yunet is None:
            cascade_path = pathlib.Path(cv2.data.haarcascades) / (
                "haarcascade_frontalface_default.xml"
            )
            self._haar = cv2.CascadeClassifier(str(cascade_path))
            if self._haar.empty():
                raise SystemExit(f"No se pudo cargar el Haar cascade: {cascade_path}")

    def detectar(self, gray: np.ndarray) -> tuple[int, int, int, int] | None:
        if self._yunet is not None:
            alto, ancho = gray.shape[:2]
            self._yunet.setInputSize((ancho, alto))
            _, caras = self._yunet.detect(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
            if caras is None or len(caras) == 0:
                return None
            mejor = max(caras, key=lambda c: c[2] * c[3])
            x, y, w, h = (int(v) for v in mejor[:4])
            return x, y, w, h

        caras = self._haar.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=6, minSize=(80, 80)
        )
        if len(caras) == 0:
            return None
        mejor = max(caras, key=lambda c: c[2] * c[3])
        x, y, w, h = (int(v) for v in mejor)
        return x, y, w, h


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
        "--entrada",
        type=float,
        default=0.40,
        help="Confianza mínima para cambiar de emoción (histéresis de entrada)",
    )
    parser.add_argument(
        "--salida",
        type=float,
        default=0.22,
        help="Confianza mínima para mantener la emoción actual (histéresis de salida)",
    )
    parser.add_argument(
        "--ventana",
        type=int,
        default=7,
        help="Inferencias promediadas antes de decidir (más alto = más estable)",
    )
    parser.add_argument(
        "--detector",
        choices=("auto", "yunet", "haar"),
        default="auto",
        help="Detector de caras: YuNet (DNN, más estable) o Haar (clásico)",
    )
    parser.add_argument(
        "--ecualizar",
        action="store_true",
        help=(
            "Ecualiza el histograma de cada cara. Por defecto NO se hace: "
            "es lo que vio el modelo al entrenar"
        ),
    )
    parser.add_argument(
        "--normalizar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Alinea brillo/contraste de la cara con el dataset (la webcam suele "
            "venir ~30%% más oscura). --no-normalizar para apagarlo"
        ),
    )
    parser.add_argument(
        "--confianza",
        type=float,
        default=None,
        help="(obsoleto) alias de --entrada",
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

    entrada = args.entrada if args.confianza is None else args.confianza
    detector = DetectorCaras(args.detector)

    cap, indice = abrir_camara(args.camara)
    print(
        f"Cámara lista (índice {indice}). Pulsa `q` para salir.\n"
        "Tip: buena luz frontal + cara grande en el cuadro ayuda mucho "
        f"(modelo ~55% val; entrada={entrada} salida={args.salida} ventana={args.ventana})."
    )

    decisor = DecisorEmocion(
        len(CLASES_MODELO),
        ventana=args.ventana,
        entrada=entrada,
        salida=args.salida,
    )
    emocion_mostrada = "indeciso"
    conf_mostrada = 0.0
    probs_mostradas: np.ndarray | None = None
    hud = Hud()
    frame_i = 0
    ultima_caja: tuple[int, int, int, int] | None = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("No se pudo leer un frame de la cámara.", file=sys.stderr)
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            caja = detector.detectar(gray)

            if caja is not None:
                ultima_caja = caja
                if frame_i % max(1, args.cada) == 0:
                    roi = roi_fer(gray, *caja)
                    if roi.size > 0:
                        if args.normalizar:
                            roi = normalizar_estadisticas(roi)
                        probs = predecir_rapido(
                            modelo, preprocess_cara(roi, args.ecualizar)
                        )
                        idx, conf_mostrada = decisor.actualizar(probs)
                        probs_mostradas = probs
                        emocion_mostrada = (
                            CLASES_MODELO[idx] if idx is not None else "indeciso"
                        )
            else:
                decisor.perder_cara()

            hud.dibujar(
                frame, ultima_caja, emocion_mostrada, conf_mostrada, probs_mostradas, time.time()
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
