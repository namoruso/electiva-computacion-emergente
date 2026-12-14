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

from emociones import CLASES_MODELO, EMOCIONES, IMAGE_SIZE, NUM_CLASES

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
    for emo in CLASES_MODELO:
        n = len(list((train_dir / emo).glob("*")))
        counts.append(max(n, 1))
    counts_arr = np.asarray(counts, dtype=np.float64)
    total = counts_arr.sum()
    pesos = total / (len(counts_arr) * counts_arr)
    pesos = pesos / pesos.mean()  # keep loss scale ~1
    return {i: float(w) for i, w in enumerate(pesos)}


def evaluar_por_clase(modelo: keras.Model, ds) -> tuple[np.ndarray, np.ndarray]:
    """Real labels and predictions over a whole dataset (for per-class metrics)."""
    y_true = np.concatenate([np.asarray(y) for _, y in ds]).astype(int)
    y_pred = np.argmax(modelo.predict(ds, verbose=0), axis=1).astype(int)
    return y_true, y_pred


def reporte_por_clase(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Recall per class plus the confusion matrix (rows real, columns predicted)."""
    n = len(CLASES_MODELO)
    matriz = np.zeros((n, n), dtype=int)
    for real, predicho in zip(y_true, y_pred):
        matriz[real, predicho] += 1
    soporte = matriz.sum(axis=1)
    recall = np.divide(np.diag(matriz), soporte, out=np.zeros(n), where=soporte > 0)
    return recall, matriz


def imprimir_reporte(recall: np.ndarray, matriz: np.ndarray) -> None:
    """Accuracy overall is not enough with an imbalanced dataset: show recall."""
    print("\nRecall por clase (test):")
    for i, clase in enumerate(CLASES_MODELO):
        print(f"  {clase:9s} {recall[i]:6.1%}  ({int(matriz[i].sum())} imágenes)")
    print(f"  recall mínimo: {recall.min():.1%}")
    print("\nMatriz de confusión (filas = real, columnas = predicho):")
    print("            " + " ".join(f"{c:>9s}" for c in CLASES_MODELO))
    for i, clase in enumerate(CLASES_MODELO):
        print(f"  {clase:9s} " + " ".join(f"{v:9d}" for v in matriz[i]))


def registrar_resultado(fila: dict, ruta: pathlib.Path) -> None:
    columnas = list(fila)
    if ruta.exists():
        with ruta.open(newline="") as f:
            cabecera = next(csv.reader(f), [])
        if cabecera != columnas:
            # Formato viejo (modelo de 7 clases): se aparta para no corromperlo.
            respaldo = ruta.with_name("resultados_7clases.csv")
            ruta.replace(respaldo)
            print(f"resultados.csv tenía otro formato; quedó como {respaldo.name}.")
    nuevo = not ruta.exists()
    with ruta.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columnas)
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
            f"Clases que se van a entrenar: {', '.join(CLASES_MODELO)}",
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
        class_names=CLASES_MODELO,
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
        class_names=CLASES_MODELO,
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
    print("class_weight:", {CLASES_MODELO[i]: round(w, 2) for i, w in class_weight.items()})

    args.salida.mkdir(parents=True, exist_ok=True)
    ruta_modelo = args.salida / "cnn_emociones.keras"

    modelo = cnn_emociones()
    modelo.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(label_smoothing=0.1),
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

    y_true, y_pred = evaluar_por_clase(modelo, val_ds)
    recall, matriz = reporte_por_clase(y_true, y_pred)
    imprimir_reporte(recall, matriz)

    fila = {
        "arquitectura": "cnn_bn_aug",
        "clases": len(CLASES_MODELO),
        "epochs": best_epoch,
        "val_loss": round(float(best_loss), 4),
        "val_accuracy": round(float(best_acc), 4),
        "recall_min": round(float(recall.min()), 4),
        "recall_por_clase": ";".join(
            f"{c}={r:.2f}" for c, r in zip(CLASES_MODELO, recall)
        ),
    }
    registrar_resultado(fila, pathlib.Path("resultados.csv"))
    print(
        f"Mejor val_accuracy={best_acc:.4f} en epoch {best_epoch}. "
        f"Modelo guardado en {ruta_modelo}"
    )
    print(
        "Ojo: val_accuracy alto con recall bajo en alguna clase significa que el "
        "modelo la está ignorando."
    )


if __name__ == "__main__":
    main()
