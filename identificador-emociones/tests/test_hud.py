"""Regresión del HUD: paleta, racha, confeti y tolerancia a estados vacíos.

El HUD se dibuja con OpenCV sobre el video en vivo; lo que se fija acá es la
lógica que no depende de "mirar la pantalla": colores por emoción, límites del
pulso, formato del porcentaje, acumulación de la racha y que el confeti sólo
aparezca con confianza alta.

Correr con:  python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import unittest

import numpy as np

import caritas
from emociones import CLASES_MODELO

CAJA = (400, 200, 260, 260)


def probs_con(emocion: str, conf: float) -> np.ndarray:
    p = np.full(len(CLASES_MODELO), (1.0 - conf) / (len(CLASES_MODELO) - 1), dtype=np.float32)
    p[CLASES_MODELO.index(emocion)] = conf
    return p


def frame() -> np.ndarray:
    return np.full((720, 1280, 3), 60, dtype=np.uint8)


class PaletaTests(unittest.TestCase):
    def test_todas_las_clases_y_el_indeciso_tienen_color(self) -> None:
        for clave in [*CLASES_MODELO, "indeciso"]:
            self.assertIn(clave, caritas.PALETA)

    def test_una_emocion_desconocida_cae_en_el_color_de_indeciso(self) -> None:
        self.assertEqual(caritas.color_emocion("euforia"), caritas.PALETA["indeciso"])

    def test_los_colores_son_distintos_entre_clases(self) -> None:
        colores = [caritas.PALETA[c] for c in CLASES_MODELO]
        self.assertEqual(len(set(colores)), len(CLASES_MODELO))


class FormatoTests(unittest.TestCase):
    def test_el_porcentaje_se_acota_entre_0_y_100(self) -> None:
        self.assertEqual(caritas.texto_confianza(0.823), "82%")
        self.assertEqual(caritas.texto_confianza(-1.0), "0%")
        self.assertEqual(caritas.texto_confianza(4.0), "100%")

    def test_el_pulso_se_mantiene_cerca_de_1(self) -> None:
        for frame_i in range(0, 40):
            for conf in (0.0, 0.5, 1.0):
                escala = caritas.escala_pulso(frame_i, conf)
                self.assertGreater(escala, 0.9)
                self.assertLess(escala, 1.1)


class HudTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hud = caritas.Hud()

    def test_la_racha_crece_mientras_se_sostiene_la_emocion(self) -> None:
        self.hud.dibujar(frame(), CAJA, "happy", 0.8, probs_con("happy", 0.8), 10.0)
        self.hud.dibujar(frame(), CAJA, "happy", 0.8, probs_con("happy", 0.8), 11.5)
        self.assertAlmostEqual(self.hud.racha, 1.5, places=3)
        self.assertAlmostEqual(self.hud.mejor_racha, 1.5, places=3)

    def test_cambiar_de_emocion_reinicia_la_racha(self) -> None:
        self.hud.dibujar(frame(), CAJA, "happy", 0.8, probs_con("happy", 0.8), 10.0)
        self.hud.dibujar(frame(), CAJA, "sad", 0.8, probs_con("sad", 0.8), 14.0)
        self.assertAlmostEqual(self.hud.racha, 0.0, places=3)

    def test_el_confeti_solo_aparece_con_confianza_alta(self) -> None:
        self.hud.dibujar(frame(), CAJA, "happy", 0.55, probs_con("happy", 0.55), 10.0)
        self.assertEqual(self.hud.particulas, [], "0.55 no debería festejar")

        self.hud.dibujar(frame(), CAJA, "angry", 0.85, probs_con("angry", 0.85), 11.0)
        self.assertGreater(len(self.hud.particulas), 0, "0.85 sí debería festejar")

    def test_el_indeciso_nunca_tira_confeti(self) -> None:
        self.hud.dibujar(frame(), CAJA, "happy", 0.9, probs_con("happy", 0.9), 10.0)
        antes = len(self.hud.particulas)
        self.assertGreater(antes, 0, "feliz con 0.9 sí festeja")

        self.hud.dibujar(frame(), CAJA, "indeciso", 0.95, probs_con("happy", 0.95), 11.0)
        self.assertLessEqual(
            len(self.hud.particulas), antes, "pasar a indeciso no debe agregar confeti"
        )

    def test_dibuja_sin_caja_y_sin_probabilidades(self) -> None:
        # Al principio no hay cara detectada ni predicciones: no debe romper.
        self.hud.dibujar(frame(), None, "indeciso", 0.0, None, 1.0)

    def test_los_fps_se_reportan_despues_de_unos_frames(self) -> None:
        for i in range(3):
            self.hud.dibujar(frame(), CAJA, "neutral", 0.6, probs_con("neutral", 0.6), float(i))
        self.assertGreater(self.hud._fps_actual(), 0.0)

    def test_el_frame_sigue_siendo_una_imagen_valida(self) -> None:
        f = frame()
        self.hud.dibujar(f, CAJA, "surprise", 0.8, probs_con("surprise", 0.8), 5.0)
        self.assertEqual(f.shape, (720, 1280, 3))
        self.assertEqual(f.dtype, np.uint8)
        self.assertGreater(int(f.max()), 60, "debería haber dibujado algo")


if __name__ == "__main__":
    unittest.main()
