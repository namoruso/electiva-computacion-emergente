"""Regresión: camara.py debe usar el backend de OpenCV correcto por OS.

El bug original forzaba cv2.CAP_V4L2 y filtraba por /dev/videoN en todas las
plataformas, así que en macOS (sin V4L2 ni /dev/video*) nunca se abría la cámara.

Correr con:  python -m unittest discover -s tests
"""

from __future__ import annotations

import sys
import unittest

import cv2

import camara


class BackendPorSistema(unittest.TestCase):
    def test_backend_mac_usa_avfoundation(self) -> None:
        if sys.platform != "darwin":
            self.skipTest("solo aplica a macOS")
        self.assertEqual(camara.BACKEND_VIDEO, cv2.CAP_AVFOUNDATION)

    def test_backend_linux_usa_v4l2(self) -> None:
        if sys.platform == "darwin":
            self.skipTest("solo aplica a Linux")
        self.assertEqual(camara.BACKEND_VIDEO, cv2.CAP_V4L2)

    def test_autodetect_no_depende_de_dev_video_en_mac(self) -> None:
        if sys.platform != "darwin":
            self.skipTest("solo aplica a macOS")
        # En macOS no existen los nodos /dev/video*: el escaneo debe probar
        # índices igual, empezando por 0 (cámara integrada).
        self.assertEqual(camara.ORDEN_INDICES[0], 0)
        self.assertGreaterEqual(len(camara.ORDEN_INDICES), 2)
        for indice in camara.ORDEN_INDICES:
            self.assertTrue(camara._nodo_video_existe(indice))


if __name__ == "__main__":
    unittest.main()
