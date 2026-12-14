"""Predice gato/perro y calcula el porcentaje de error de las fotos trampa.

No redefine la arquitectura: el archivo `.keras` ya la contiene.

Uso:
    python predecir.py trampa/perro_disfrazado.jpg trampa/muffin.jpg
    python predecir.py trampa/*.jpg --esperado perro
"""

import argparse
import pathlib

import keras
import numpy as np


def elegir_modelo() -> pathlib.Path:
    """Si hay un solo modelo entrenado, lo usa; si no, obliga a elegir."""
    candidatos = sorted(pathlib.Path("modelos").glob("*.keras"))
    if len(candidatos) != 1:
        raise SystemExit(
            f"Hay {len(candidatos)} modelos en modelos/. "
            "Indica uno con --modelo ruta/al/modelo.keras"
        )
    return candidatos[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("imagenes", nargs="+")
    parser.add_argument("--modelo", type=pathlib.Path, default=None)
    parser.add_argument("--esperado", choices=["gato", "perro"], default=None)
    args = parser.parse_args()

    modelo = keras.models.load_model(args.modelo or elegir_modelo())
    alto, ancho = modelo.input_shape[1:3]  # no se repite la constante

    imagenes = [
        keras.utils.load_img(r, target_size=(alto, ancho)) for r in args.imagenes
    ]
    lote = np.stack([keras.utils.img_to_array(img) for img in imagenes])
    probs = np.asarray(modelo.predict(lote, verbose=0)).ravel()

    for ruta, p in zip(args.imagenes, probs):
        linea = f"{ruta}: {100 * (1 - p):.1f}% gato | {100 * p:.1f}% perro"
        if args.esperado:
            prob_correcta = 1 - p if args.esperado == "gato" else p
            error = 100 * (1 - prob_correcta)
            linea += f"  -> esperado {args.esperado}, error {error:.1f}%"
        print(linea)


if __name__ == "__main__":
    main()
