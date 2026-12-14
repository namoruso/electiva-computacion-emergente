"""Regresión: encuadre tipo FER-2013 y normalización de brillo.

La webcam le pasaba al modelo un recorte demasiado ajustado (sin frente ni
mentón) y ~30% más oscuro que el dataset; con eso el modelo decía "neutral" casi
siempre aunque en el test set acierte 71%.

Correr con:  python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import unittest

import numpy as np

import camara


class EncuadreFERTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.full((480, 640), 90, dtype=np.uint8)
        # Caja de cara centrada con la proporción alto/ancho de FER-2013.
        ancho = 100
        alto = int(round(ancho * camara.FER_ALTO_REL / camara.FER_ANCHO_REL))
        self.caja = (270, 140, ancho, alto)

    def test_el_recorte_es_cuadrado(self) -> None:
        roi = camara.roi_fer(self.frame, *self.caja)
        self.assertEqual(roi.shape[0], roi.shape[1])

    def test_la_cara_ocupa_la_proporcion_del_dataset(self) -> None:
        x, y, w, h = self.caja
        roi = camara.roi_fer(self.frame, x, y, w, h)
        lado = roi.shape[1]
        # En FER-2013 la caja de la cara es ~82% del ancho y ~94% del alto.
        self.assertAlmostEqual(w / lado, camara.FER_ANCHO_REL, places=1)
        self.assertAlmostEqual(h / lado, camara.FER_ALTO_REL, places=1)

    def test_incluye_frente_y_menton(self) -> None:
        x, y, w, h = self.caja
        roi = camara.roi_fer(self.frame, x, y, w, h)
        self.assertGreater(roi.shape[0], h, "el recorte debe ser más alto que la caja")
        self.assertGreater(roi.shape[1], w, "el recorte debe ser más ancho que la caja")

    def test_cara_pegada_al_borde_no_rompe_el_recorte(self) -> None:
        roi = camara.roi_fer(self.frame, 0, 0, 100, 130)
        self.assertEqual(roi.shape[0], roi.shape[1])
        self.assertGreater(roi.size, 0)


class NormalizacionBrilloTests(unittest.TestCase):
    def test_una_cara_oscura_se_acerca_a_la_media_del_dataset(self) -> None:
        oscura = np.clip(
            np.random.default_rng(0).normal(85, 20, (64, 64)), 0, 255
        ).astype(np.uint8)
        salida = camara.normalizar_estadisticas(oscura)
        self.assertAlmostEqual(float(salida.mean()), camara.FER_MEDIA, delta=2.0)
        self.assertAlmostEqual(float(salida.std()), camara.FER_DESVIO, delta=2.0)

    def test_una_imagen_plana_no_se_toca(self) -> None:
        plana = np.full((32, 32), 200, dtype=np.uint8)
        self.assertTrue(np.array_equal(camara.normalizar_estadisticas(plana), plana))

    def test_el_rango_sigue_siendo_uint8(self) -> None:
        salida = camara.normalizar_estadisticas(np.full((16, 16), 5, dtype=np.uint8))
        self.assertEqual(salida.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
