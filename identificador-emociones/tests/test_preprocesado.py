"""Regresión: el preprocesado de camara.py debe ser el mismo que vio el modelo.

camara.py aplicaba cv2.equalizeHist antes de predecir, pero entrenar.py y
predecir.py no lo hacen. Ese desfasaje (train/serve skew) le daba al modelo un
histograma que nunca vio durante el entrenamiento.

Correr con:  python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import unittest

import numpy as np

import camara
import predecir


class PreprocesadoConsistenteTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        # ROI sintética no uniforme: si se ecualiza, cambia.
        self.roi = rng.integers(0, 120, (96, 96), dtype=np.uint8)

    def test_camara_y_predecir_producen_la_misma_entrada(self) -> None:
        self.assertTrue(
            np.array_equal(
                camara.preprocess_cara(self.roi), predecir.preprocess_cara(self.roi)
            ),
            "la webcam debe alimentar al modelo igual que la inferencia sobre fotos",
        )

    def test_la_forma_del_batch_es_la_esperada(self) -> None:
        batch = camara.preprocess_cara(self.roi)
        self.assertEqual(batch.shape, (1, 48, 48, 1))
        self.assertEqual(batch.dtype, np.float32)

    def test_ecualizar_sigue_disponible_como_opcion(self) -> None:
        con = camara.preprocess_cara(self.roi, ecualizar=True)
        sin = camara.preprocess_cara(self.roi)
        self.assertEqual(con.shape, sin.shape)
        self.assertFalse(
            np.array_equal(con, sin), "con ecualizar=True el histograma debe cambiar"
        )


if __name__ == "__main__":
    unittest.main()
