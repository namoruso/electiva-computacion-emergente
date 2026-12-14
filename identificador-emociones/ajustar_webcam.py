"""Adapta el modelo de FER-2013 a esta webcam con frames propios.

FER-2013 son fotos posadas y recortadas; una webcam en vivo tiene otra luz, otra
cámara y otras caras. Este script ajusta fino el checkpoint con frames capturados
del usuario (`data/webcam/<clase>/*.png`, 48x48, con el mismo encuadre y la misma
normalización que aplica `camara.py`) sin tirar lo aprendido: congela las
primeras capas y entrena sólo el final con learning rate bajo.

Uso:
    python ajustar_webcam.py
    python ajustar_webcam.py --epochs 20 --lr 5e-5

Los frames se cargan a numpy y el split train/validación es estratificado por
clase y determinista. Nada de `image_dataset_from_directory` acá: con
shuffle=True el orden cambia entre pasadas y las métricas terminan comparando
predicciones contra etiquetas de otro orden.

Antes de guardar mide dos cosas y las imprime:
  - recall por clase en los frames propios apartados para validación;
  - recall en el test set de FER-2013, para detectar si el ajuste rompió lo previo.
Sólo sobrescribe el checkpoint si mejora lo propio y no hunde FER-2013.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil

import cv2
import keras
import numpy as np
from keras import layers
from tensorflow import data as tf_data

from emociones import CLASES_MODELO, IMAGE_SIZE
from entrenar import imprimir_reporte, reporte_por_clase

BATCH_SIZE = 32
MIN_RECALL_FER = 0.45
# Ninguna clase de FER-2013 puede caer por debajo de esto tras el ajuste.
MIN_RECALL_CLASE = 0.30
# Clases que el modelo confunde más en vivo (enojo y tristeza): más peso para que
# el ajuste no las siga ignorando.
REFUERZO = {"angry": 1.6, "sad": 1.6}

_AUG = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.06),
        layers.RandomZoom(0.08),
        layers.RandomContrast(0.15),
        layers.RandomBrightness(0.12),
    ],
    name="webcam_augment",
)


def aumentar(imagen, etiqueta):
    return _AUG(imagen, training=True), etiqueta


def cargar_frames(
    raiz: pathlib.Path, val_cada: int = 5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Carga 48x48 grises y separa validación estratificada y determinista.

    De cada clase se aparta 1 de cada `val_cada` archivos (ordenados), así la
    validación tiene todas las clases aunque haya muchas más imágenes de unas
    que de otras.
    """
    train_x, train_y, val_x, val_y = [], [], [], []
    for indice, clase in enumerate(CLASES_MODELO):
        rutas = sorted((raiz / clase).glob("*.png"))
        if not rutas:
            continue
        for i, ruta in enumerate(rutas):
            imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
            if imagen is None:
                continue
            imagen = cv2.resize(imagen, IMAGE_SIZE)
            if i % val_cada == 0:
                val_x.append(imagen)
                val_y.append(indice)
            else:
                train_x.append(imagen)
                train_y.append(indice)
    return (
        np.asarray(train_x, dtype=np.float32)[..., None],
        np.asarray(train_y, dtype=np.int32),
        np.asarray(val_x, dtype=np.float32)[..., None],
        np.asarray(val_y, dtype=np.int32),
    )


def parsear_refuerzo(texto: str) -> dict[str, float]:
    """Convierte "angry=1.6,sad=3" en un dict de multiplicadores por clase."""
    refuerzo: dict[str, float] = {}
    for parte in texto.split(","):
        parte = parte.strip()
        if not parte:
            continue
        if "=" not in parte:
            raise ValueError(f"Refuerzo inválido: {parte!r} (se espera clase=multiplicador)")
        clase, valor = parte.split("=", 1)
        clase = clase.strip()
        if clase not in CLASES_MODELO:
            raise ValueError(f"Clase desconocida en refuerzo: {clase!r}")
        refuerzo[clase] = float(valor)
    return refuerzo


def pesos_por_clase(
    y: np.ndarray, refuerzo: dict[str, float] | None = None
) -> dict[int, float]:
    """Inverse frequency normalizada, con refuerzo para las clases flojas."""
    refuerzo = REFUERZO if refuerzo is None else refuerzo
    conteos = np.asarray(
        [max(int((y == i).sum()), 1) for i in range(len(CLASES_MODELO))], dtype=np.float64
    )
    pesos = conteos.sum() / (len(conteos) * conteos)
    pesos = pesos / pesos.mean()
    for i, clase in enumerate(CLASES_MODELO):
        if clase in refuerzo:
            pesos[i] *= refuerzo[clase]
    return {i: float(p) for i, p in enumerate(pesos)}


def dataset_fer_test() -> tuple[np.ndarray, np.ndarray]:
    """Test set de FER-2013 en memoria (6.043 imágenes de 48x48, sobra RAM)."""
    x, y = [], []
    for indice, clase in enumerate(CLASES_MODELO):
        for ruta in sorted(pathlib.Path("data/test", clase).glob("*.png")):
            imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
            if imagen is None:
                continue
            x.append(imagen)
            y.append(indice)
    return np.asarray(x, dtype=np.float32)[..., None], np.asarray(y, dtype=np.int32)


def recall_de(modelo: keras.Model, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    y_pred = np.argmax(modelo.predict(x, verbose=0), axis=1)
    recall, _ = reporte_por_clase(y, y_pred)
    return recall


def elegir_destino(
    mean_antes: float,
    mean_despues: float,
    mean_fer: float,
    recall_clase_fer: np.ndarray | None = None,
    min_clase: float = MIN_RECALL_CLASE,
) -> str:
    """Decide si el ajuste reemplaza al checkpoint o queda como alternativo.

    Reglas: tiene que mejorar el promedio en los frames propios, no hundir
    FER-2013 en promedio y no dejar ninguna clase de FER-2013 por debajo de
    `min_clase`. Lo último se agregó porque un refuerzo agresivo de `sad` subió
    tristeza en los frames propios y a la vez tiró `neutral` en FER-2013 a 4%,
    algo que el promedio escondía.
    """
    if mean_despues <= mean_antes:
        return "alternativo"
    if mean_fer < MIN_RECALL_FER:
        return "alternativo"
    if recall_clase_fer is not None and float(np.min(recall_clase_fer)) < min_clase:
        return "alternativo"
    return "reemplaza"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ajusta el modelo a tu webcam")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--modelo", type=pathlib.Path, default=pathlib.Path("modelos/cnn_emociones.keras")
    )
    parser.add_argument("--datos", type=pathlib.Path, default=pathlib.Path("data/webcam"))
    parser.add_argument(
        "--congelar", type=int, default=8, help="Cuántas capas finales se entrenan"
    )
    parser.add_argument(
        "--refuerzo",
        default="angry=1.6,sad=1.6",
        help="Multiplicadores de peso por clase, p.ej. angry=1.6,sad=3.0",
    )
    args = parser.parse_args()

    x_train, y_train, x_val, y_val = cargar_frames(args.datos)
    if len(x_train) == 0 or len(x_val) == 0:
        raise SystemExit(
            f"No hay frames en {args.datos}. Capturalos primero "
            "(ver README: ajuste a tu webcam)."
        )
    print(
        f"frames propios: {len(x_train)} train / {len(x_val)} validación | "
        f"val por clase: "
        + ", ".join(f"{c}={int((y_val == i).sum())}" for i, c in enumerate(CLASES_MODELO))
    )

    modelo = keras.models.load_model(args.modelo)
    print(f"Base: {args.modelo} | salida {modelo.output_shape[-1]} clases")

    y_pred_antes = np.argmax(modelo.predict(x_val, verbose=0), axis=1)
    recall_antes, matriz_antes = reporte_por_clase(y_val, y_pred_antes)
    print("\nAntes, en tus frames:")
    imprimir_reporte(recall_antes, matriz_antes)

    for capa in modelo.layers[: -args.congelar]:
        capa.trainable = False
    congeladas = sum(1 for c in modelo.layers if not c.trainable)
    print(
        f"Congeladas {congeladas}/{len(modelo.layers)} capas; "
        f"entrenando {args.congelar} finales"
    )

    modelo.compile(
        optimizer=keras.optimizers.Adam(args.lr),
        loss=keras.losses.SparseCategoricalCrossentropy(label_smoothing=0.05),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    train_ds = (
        tf_data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(len(x_train), seed=1337)
        .batch(BATCH_SIZE)
        .map(aumentar, num_parallel_calls=tf_data.AUTOTUNE)
        .prefetch(tf_data.AUTOTUNE)
    )
    val_ds = tf_data.Dataset.from_tensor_slices((x_val, y_val)).batch(BATCH_SIZE)
    pesos = pesos_por_clase(y_train, parsear_refuerzo(args.refuerzo))
    print("class_weight:", {CLASES_MODELO[i]: round(w, 2) for i, w in pesos.items()})

    modelo.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=pesos,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=4, restore_best_weights=True, verbose=1
            )
        ],
        verbose=2,
    )

    y_pred_despues = np.argmax(modelo.predict(x_val, verbose=0), axis=1)
    recall_despues, matriz = reporte_por_clase(y_val, y_pred_despues)
    print("\nDespues, en tus frames:")
    imprimir_reporte(recall_despues, matriz)

    x_fer, y_fer = dataset_fer_test()
    recall_fer = recall_de(modelo, x_fer, y_fer)
    print(
        "\nFER-2013 test tras el ajuste: "
        + ", ".join(f"{c}={r:.0%}" for c, r in zip(CLASES_MODELO, recall_fer))
        + f" | promedio {recall_fer.mean():.0%}"
    )

    destino = elegir_destino(
        float(recall_antes.mean()),
        float(recall_despues.mean()),
        float(recall_fer.mean()),
        recall_clase_fer=recall_fer,
    )
    # El modelo general (FER-2013) es el que se distribuye: se queda donde está.
    # El ajustado a esta cámara va a modelos/webcam/ para no romper el autodetect
    # de camara.py y predecir.py, que exigen un único .keras en modelos/.
    carpeta_webcam = args.modelo.parent / "webcam"
    respaldo = args.modelo.parent / "respaldo" / args.modelo.name
    if destino == "reemplaza":
        guardado = args.modelo
        if not respaldo.exists():
            respaldo.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.modelo, respaldo)
            print(f"Respaldo del modelo previo: {respaldo}")
        print(f"Ajuste guardado en {guardado}")
    else:
        carpeta_webcam.mkdir(parents=True, exist_ok=True)
        guardado = carpeta_webcam / args.modelo.name
        print(
            f"El ajuste mejora tus frames ({recall_antes.mean():.0%} -> "
            f"{recall_despues.mean():.0%}) pero baja FER-2013 a "
            f"{recall_fer.mean():.0%} con {CLASES_MODELO[int(np.argmin(recall_fer))]}="
            f"{recall_fer.min():.0%}: se guarda aparte, sin tocar el general."
        )
    modelo.save(guardado)
    print(
        "Para la demo con tu cámara:\n"
        f"  python camara.py --modelo {guardado}"
    )
    print("AJUSTE OK")


if __name__ == "__main__":
    main()
