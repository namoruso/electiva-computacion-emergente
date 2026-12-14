"""Regresión: split estratificado y guardián del ajuste a la webcam.

Dos cosas se rompieron al escribir `ajustar_webcam.py` y quedan fijadas acá:

1. El split de validación debe tener todas las clases. Con
   `image_dataset_from_directory(..., shuffle=False)` keras toma el 20% final del
   listado ordenado por carpeta, así que la validación quedaba con una o dos
   clases y las métricas mentían.
2. El ajuste no puede reemplazar el checkpoint si empeora los frames propios o
   hunde FER-2013.

Correr con:  python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import pathlib
import shutil
import tempfile
import unittest

import cv2
import numpy as np

import ajustar_webcam as aw
from emociones import CLASES_MODELO


class SplitEstratificadoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # 10 frames por clase; la última clase recibe muchos más, para que un
        # split por orden de carpeta las dejaría afuera de la validación.
        for i, clase in enumerate(CLASES_MODELO):
            carpeta = self.tmp / clase
            carpeta.mkdir(parents=True)
            cantidad = 10 if i < len(CLASES_MODELO) - 1 else 40
            for j in range(cantidad):
                imagen = np.full((48, 48), 40 + j, dtype=np.uint8)
                cv2.imwrite(str(carpeta / f"{j:04d}.png"), imagen)

    def test_la_validacion_tiene_todas_las_clases(self) -> None:
        _, _, _, y_val = aw.cargar_frames(self.tmp)
        self.assertEqual(sorted(set(y_val.tolist())), list(range(len(CLASES_MODELO))))

    def test_el_split_es_determinista(self) -> None:
        primera = aw.cargar_frames(self.tmp)
        segunda = aw.cargar_frames(self.tmp)
        for a, b in zip(primera[1:], segunda[1:]):
            self.assertTrue(np.array_equal(a, b))

    def test_separa_una_de_cada_cinco_por_clase(self) -> None:
        _, y_train, _, y_val = aw.cargar_frames(self.tmp)
        for indice in range(len(CLASES_MODELO)):
            total = int((y_train == indice).sum() + (y_val == indice).sum())
            esperado = max(1, len(range(0, total, 5)))
            self.assertEqual(int((y_val == indice).sum()), esperado)


class GuardianDelAjusteTests(unittest.TestCase):
    def test_reemplaza_cuando_mejora_lo_propio_sin_hundir_fer(self) -> None:
        self.assertEqual(aw.elegir_destino(0.20, 0.45, 0.70), "reemplaza")

    def test_no_reemplaza_si_empeora_los_frames_propios(self) -> None:
        self.assertEqual(aw.elegir_destino(0.30, 0.28, 0.70), "alternativo")

    def test_no_reemplaza_si_hunde_fer_2013(self) -> None:
        self.assertEqual(aw.elegir_destino(0.20, 0.50, 0.40), "alternativo")


class GuardianPisoPorClaseTests(unittest.TestCase):
    def test_no_reemplaza_si_una_clase_de_fer_queda_hundida(self) -> None:
        # Caso real: sad refuerza ×6 -> neutral en FER-2013 cae a 4%.
        recall_fer = np.array([0.62, 0.58, 0.04, 0.83, 0.89])
        self.assertEqual(
            aw.elegir_destino(0.36, 0.77, 0.59, recall_clase_fer=recall_fer),
            "alternativo",
        )

    def test_reemplaza_si_todas_las_clases_estan_por_encima_del_piso(self) -> None:
        recall_fer = np.array([0.62, 0.58, 0.55, 0.70, 0.89])
        self.assertEqual(
            aw.elegir_destino(0.36, 0.77, 0.67, recall_clase_fer=recall_fer),
            "reemplaza",
        )


if __name__ == "__main__":
    unittest.main()
