"""Regresión: estabilidad temporal de la etiqueta en camara.py.

El comportamiento que se fija:
  - una predicción ruidosa aislada no debe cambiar la emoción mostrada;
  - un cambio sostenido sí debe cambiarla (y rápido);
  - con confianza por debajo del umbral de salida se muestra "indeciso" (None);
  - si la cara desaparece, el decisor se olvida de lo anterior.

Correr con:  python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import unittest

import numpy as np

import camara
from emociones import CLASES_MODELO

N = len(CLASES_MODELO)
HAPPY = CLASES_MODELO.index("happy")
ANGRY = CLASES_MODELO.index("angry")


def probs(indice: int, valor: float) -> np.ndarray:
    """Vector de probabilidades con `valor` en `indice` y el resto repartido."""
    resto = (1.0 - valor) / (N - 1)
    p = np.full(N, resto, dtype=np.float32)
    p[indice] = valor
    return p


class DecisorEmocionTests(unittest.TestCase):
    def test_una_prediccion_ruidosa_no_cambia_la_emocion(self) -> None:
        d = camara.DecisorEmocion(N, ventana=7, entrada=0.40, salida=0.22, olvido=3)
        for _ in range(7):
            etiqueta, _ = d.actualizar(probs(HAPPY, 0.90))
        self.assertEqual(etiqueta, HAPPY)

        etiqueta, _ = d.actualizar(probs(ANGRY, 0.90))
        self.assertEqual(etiqueta, HAPPY, "un solo frame no debe dar vuelta la etiqueta")

    def test_un_cambio_sostenido_si_cambia_la_emocion(self) -> None:
        d = camara.DecisorEmocion(N, ventana=7, entrada=0.40, salida=0.22, olvido=3)
        for _ in range(7):
            d.actualizar(probs(HAPPY, 0.90))
        etiqueta = HAPPY
        for _ in range(7):
            etiqueta, _ = d.actualizar(probs(ANGRY, 0.90))
        self.assertEqual(etiqueta, ANGRY, "una expresión sostenida debe terminar ganando")

    def test_confianza_baja_muestra_indeciso(self) -> None:
        d = camara.DecisorEmocion(N, ventana=2, entrada=0.40, salida=0.22, olvido=3)
        for _ in range(2):
            d.actualizar(probs(HAPPY, 0.90))
        # 0.21 sigue siendo la clase top (uniforme = 1/N = 0.20) pero queda
        # debajo del umbral de salida, así que no se afirma ninguna emoción.
        etiqueta, conf = None, 1.0
        for _ in range(2):
            etiqueta, conf = d.actualizar(probs(HAPPY, 0.21))
        self.assertIsNone(etiqueta, "debajo del umbral de salida no se afirma una emoción")
        self.assertLess(conf, 0.22)

    def test_perder_la_cara_reinicia_el_estado(self) -> None:
        d = camara.DecisorEmocion(N, ventana=7, entrada=0.40, salida=0.22, olvido=2)
        for _ in range(7):
            d.actualizar(probs(HAPPY, 0.90))
        d.perder_cara()
        d.perder_cara()
        self.assertIsNone(d.indice)

        # Sin historial viejo, una predicción nueva alcanza para arrancar.
        etiqueta, _ = d.actualizar(probs(ANGRY, 0.50))
        self.assertEqual(etiqueta, ANGRY)

    def test_un_frame_sin_cara_no_borra_todo(self) -> None:
        d = camara.DecisorEmocion(N, ventana=7, entrada=0.40, salida=0.22, olvido=3)
        for _ in range(7):
            d.actualizar(probs(HAPPY, 0.90))
        d.perder_cara()
        etiqueta, _ = d.actualizar(probs(HAPPY, 0.90))
        self.assertEqual(etiqueta, HAPPY, "un parpadeo de detección no debe reiniciar")


if __name__ == "__main__":
    unittest.main()
