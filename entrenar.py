"""Clase 2 - Perros vs Gatos: CNN simple (version base del equipo).

Arquitectura de las diapositivas:
    Conv2D 32 -> 64 -> 128 + MaxPooling + Flatten + Dense + Sigmoid

Sobre esta base, cada integrante agrega su optimizacion en su propia rama:

    feat/augmentacion-datos          Integrante 1
    feat/dropout-regularizacion      Integrante 2
    feat/mobilenet-transfer          Integrante 3

Ver README.md para el flujo de trabajo con Git.
"""

import argparse
import csv
import pathlib
import zipfile

import keras
from keras import layers
from PIL import Image
from tensorflow import data as tf_data

URL = (
    "https://download.microsoft.com/download/"
    "3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip"
)
# Diapositiva 10: el lote entra como (32, 180, 180, 3).
IMAGE_SIZE = (180, 180)
BATCH_SIZE = 32


def descargar_petimages(data_dir: pathlib.Path) -> pathlib.Path:
    """Descarga y extrae el dataset una sola vez. Devuelve la carpeta PetImages."""
    pet = data_dir / "PetImages"
    if pet.exists():
        return pet

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = keras.utils.get_file("catdog.zip", URL, cache_dir=str(data_dir))
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_dir)
    return pet


def eliminar_corruptas(pet: pathlib.Path) -> None:
    """Una sola pasada de validacion, antes de entrenar."""
    eliminadas = 0
    for ruta in pet.glob("*/*"):
        try:
            with Image.open(ruta) as img:
                img.verify()
        except Exception:
            ruta.unlink()
            eliminadas += 1
    print(f"Imagenes corruptas eliminadas: {eliminadas}")


def cnn_simple() -> keras.Model:
    """3 bloques Conv2D + MaxPooling, aplanado y una neurona con Sigmoid."""
    entradas = keras.Input(shape=IMAGE_SIZE + (3,))
    x = layers.Rescaling(1.0 / 255)(entradas)  # [0, 255] -> [0, 1]
    for filtros in (32, 64, 128):
        x = layers.Conv2D(filtros, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    # Sigmoid: p = 0 -> gato, p = 1 -> perro (diapositiva 15).
    return keras.Model(entradas, layers.Dense(1, activation="sigmoid")(x))


def registrar_resultado(fila: dict, ruta: pathlib.Path) -> None:
    """Acumula metricas para comparar los experimentos del equipo."""
    nuevo = not ruta.exists()
    with ruta.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fila))
        if nuevo:
            writer.writeheader()
        writer.writerow(fila)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data"))
    parser.add_argument("--salida", type=pathlib.Path, default=pathlib.Path("modelos"))
    args = parser.parse_args()

    pet = descargar_petimages(args.data)
    eliminar_corruptas(pet)

    train_ds, val_ds = keras.utils.image_dataset_from_directory(
        pet,
        validation_split=0.2,
        subset="both",
        seed=1337,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    train_ds = train_ds.prefetch(tf_data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf_data.AUTOTUNE)

    modelo = cnn_simple()
    modelo.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy")],
    )
    historia = modelo.fit(train_ds, epochs=args.epochs, validation_data=val_ds)

    # El esquema de resultados es fijo: cada rama solo cambia su valor.
    fila = {
        "arquitectura": "cnn",
        "augment": False,
        "dropout": 0.0,
        "epochs": args.epochs,
        "val_loss": round(historia.history["val_loss"][-1], 4),
        "val_accuracy": round(historia.history["val_accuracy"][-1], 4),
    }
    args.salida.mkdir(parents=True, exist_ok=True)
    nombre = (
        f"{fila['arquitectura']}_aug{int(fila['augment'])}"
        f"_do{fila['dropout']}.keras"
    )
    modelo.save(args.salida / nombre)
    registrar_resultado(fila, pathlib.Path("resultados.csv"))
    print(f"Modelo guardado en {args.salida / nombre}")


if __name__ == "__main__":
    main()
