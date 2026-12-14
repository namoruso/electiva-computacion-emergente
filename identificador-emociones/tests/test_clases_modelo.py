"""Regresión: las 5 clases del modelo son una sola fuente de verdad.

El índice de salida del softmax es la posición en CLASES_MODELO, así que
entrenar, predecir y la webcam tienen que coincidir. Si alguien agrega o mueve
una clase y olvida un script, las etiquetas salen corridas sin ningún error.

Correr con:  python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import unittest

import camara
import emociones
import predecir


class ClasesDelModeloTests(unittest.TestCase):
    def test_son_las_cinco_acordadas_en_orden(self) -> None:
        self.assertEqual(
            emociones.CLASES_MODELO,
            ["angry", "happy", "neutral", "sad", "surprise"],
        )

    def test_todas_pertenecen_al_dataset_fer2013(self) -> None:
        for clase in emociones.CLASES_MODELO:
            self.assertIn(clase, emociones.EMOCIONES)

    def test_num_clases_sigue_a_las_clases_del_modelo(self) -> None:
        self.assertEqual(emociones.NUM_CLASES, len(emociones.CLASES_MODELO))
        self.assertEqual(emociones.NUM_CLASES, 5)

    def test_inferencia_usa_las_mismas_clases_que_el_entrenamiento(self) -> None:
        self.assertIs(camara.CLASES_MODELO, emociones.CLASES_MODELO)
        self.assertIs(predecir.CLASES_MODELO, emociones.CLASES_MODELO)

    def test_cada_clase_tiene_etiqueta_en_espanol(self) -> None:
        for clase in emociones.CLASES_MODELO:
            self.assertIn(clase, emociones.ETIQUETAS_ES)


if __name__ == "__main__":
    unittest.main()
