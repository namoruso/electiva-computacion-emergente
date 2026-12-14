"""Train a regularized CNN on FER-2013 (better webcam generalization).

Upgrades vs the first baseline:
  - Augmentation (flip / small rotation / zoom / translation)
  - BatchNorm + Dropout
  - Class weights (disgust is tiny)
  - EarlyStopping + ReduceLROnPlateau + save *best* val_accuracy weights

Dataset layout:
    data/train/<emotion>/*.png
    data/test/<emotion>/*.png
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import keras
import numpy as np
from keras import layers
from tensorflow import data as tf_data

from emociones import EMOCIONES, IMAGE_SIZE, NUM_CLASES

BATCH_SIZE = 64


def cnn_emociones() -> keras.Model:
    """Compact CNN with regularization for 48x48 grayscale faces."""
    entradas = keras.Input(shape=IMAGE_SIZE + (1,))
    x = layers.Rescaling(1.0 / 255)(entradas)

    for filtros, drop in ((32, 0.25), (64, 0.25), (128, 0.3)):
        x = layers.Conv2D(filtros, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filtros, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(drop)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)
    salidas = layers.Dense(NUM_CLASES, activation="softmax")(x)
    return keras.Model(entradas, salidas)


# Create once — building Random* layers inside Dataset.map is slow/fragile.
_AUG = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomTranslation(0.08, 0.08),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ],
    name="fer_augment",
)


def augmentar(imagen, etiqueta):
    return _AUG(imagen, training=True), etiqueta


def pesos_por_clase(train_dir: pathlib.Path) -> dict[int, float]:
    """Inverse-frequency weights so rare classes (disgust) are not ignored."""
    counts = []
    for emo in EMOCIONES:
        n = len(list((train_dir / emo).glob("*")))
        counts.append(max(n, 1))
    counts_arr = np.asarray(counts, dtype=np.float64)
    total = counts_arr.sum()
    pesos = total / (len(counts_arr) * counts_arr)
    pesos = pesos / pesos.mean()  # keep loss scale ~1
    return {i: float(w) for i, w in enumerate(pesos)}


def registrar_resultado(fila: dict, ruta: pathlib.Path) -> None:
    nuevo = not ruta.exists()
    with ruta.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fila))
        if nuevo:
            writer.writeheader()
        writer.writerow(fila)


def exigir_dataset(data_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    train = data_dir / "train"
    test = data_dir / "test"
    if not train.is_dir() or not test.is_dir():
        print(
            "No se encontró el dataset FER-2013.\n"
            "Corre: ./descargar_dataset.sh\n"
            f"Emociones esperadas: {', '.join(EMOCIONES)}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    return train, test


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena CNN de emociones (FER-2013)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    parser.add_argument("--salida", type=pathlib.Path, default=pathlib.Path("modelos"))
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()

    train_dir, test_dir = exigir_dataset(args.data)

    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        class_names=EMOCIONES,
        color_mode="grayscale",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=1337,
    )
    val_ds = keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        class_names=EMOCIONES,
        color_mode="grayscale",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    train_ds = (
        train_ds.map(augmentar, num_parallel_calls=tf_data.AUTOTUNE)
        .prefetch(tf_data.AUTOTUNE)
    )
    val_ds = val_ds.prefetch(tf_data.AUTOTUNE)

    class_weight = pesos_por_clase(train_dir)
    print("class_weight:", {EMOCIONES[i]: round(w, 2) for i, w in class_weight.items()})

    args.salida.mkdir(parents=True, exist_ok=True)
    ruta_modelo = args.salida / "cnn_emociones.keras"

    modelo = cnn_emociones()
    modelo.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(ruta_modelo),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    historia = modelo.fit(
        train_ds,
        epochs=args.epochs,
        validation_data=val_ds,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    # Ensure best weights are on disk even if checkpoint path differed.
    modelo.save(ruta_modelo)

    best_acc = max(historia.history["val_accuracy"])
    best_epoch = int(np.argmax(historia.history["val_accuracy"])) + 1
    best_loss = historia.history["val_loss"][best_epoch - 1]
    fila = {
        "arquitectura": "cnn_bn_aug",
        "epochs": best_epoch,
        "val_loss": round(float(best_loss), 4),
        "val_accuracy": round(float(best_acc), 4),
    }
    registrar_resultado(fila, pathlib.Path("resultados.csv"))
    print(
        f"Mejor val_accuracy={best_acc:.4f} en epoch {best_epoch}. "
        f"Modelo guardado en {ruta_modelo}"
    )


if __name__ == "__main__":
    main()
