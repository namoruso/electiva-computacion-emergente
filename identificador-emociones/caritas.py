"""Dibujo del HUD del demo: carita grande, barras por emoción, racha y confeti.

Todo con primitivas de OpenCV (sin fuentes emoji ni assets): tiene que andar en
la notebook de cualquiera que clone el repo.
"""

from __future__ import annotations

import collections
import math
import random

import cv2
import numpy as np

from emociones import CLASES_MODELO, ETIQUETAS_ES

# Un color por emoción: es lo que hace legible el demo de un vistazo.
PALETA = {
    "happy": (0, 215, 255),  # dorado
    "angry": (60, 60, 235),  # rojo
    "sad": (235, 150, 60),  # azul
    "surprise": (255, 120, 220),  # violeta
    "neutral": (210, 210, 210),  # gris claro
    "indeciso": (130, 130, 130),  # gris
}
OSCURO = (28, 28, 32)
BLANCO = (245, 245, 245)


def color_emocion(emocion: str) -> tuple[int, int, int]:
    return PALETA.get(emocion, PALETA["indeciso"])


def escala_pulso(frame_i: int, conf: float, amplitud: float = 0.07) -> float:
    """Latido suave de la carita; late más cuando hay más confianza."""
    return 1.0 + amplitud * max(0.0, min(1.0, conf)) * math.sin(frame_i / 6.0)


def texto_confianza(conf: float) -> str:
    return f"{max(0.0, min(1.0, conf)) * 100:.0f}%"


def _aclarar(color: tuple[int, int, int], factor: float = 0.45) -> tuple[int, int, int]:
    return tuple(int(c + (255 - c) * factor) for c in color)  # type: ignore[return-value]


def _oscurecer(color: tuple[int, int, int], factor: float = 0.55) -> tuple[int, int, int]:
    return tuple(int(c * factor) for c in color)  # type: ignore[return-value]


def panel(frame: np.ndarray, x0: int, y0: int, x1: int, y1: int, alpha: float = 0.62) -> None:
    """Rectángulo redondeado semitransparente.

    Mezcla sólo el recorte del panel, no el frame entero: con 1080p y tres
    paneles por frame, copiar la imagen completa costaba fps de verdad.
    """
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(frame.shape[1] - 1, x1), min(frame.shape[0] - 1, y1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return
    roi = frame[y0:y1, x0:x1]
    alto, ancho = roi.shape[:2]
    radio = min(18, ancho // 2, alto // 2)
    capa = roi.copy()
    cv2.rectangle(capa, (radio, 0), (ancho - radio, alto), OSCURO, -1)
    cv2.rectangle(capa, (0, radio), (ancho, alto - radio), OSCURO, -1)
    for cx, cy in (
        (radio, radio),
        (ancho - radio, radio),
        (radio, alto - radio),
        (ancho - radio, alto - radio),
    ):
        cv2.circle(capa, (cx, cy), radio, OSCURO, -1)
    cv2.addWeighted(capa, alpha, roi, 1 - alpha, 0, roi)


def _texto(
    frame: np.ndarray,
    texto: str,
    x: int,
    y: int,
    escala: float = 0.6,
    color: tuple[int, int, int] = BLANCO,
    grosor: int = 2,
    centrado: bool = False,
) -> None:
    if centrado:
        (ancho, _), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_DUPLEX, escala, grosor)
        x -= ancho // 2
    cv2.putText(frame, texto, (x + 1, y + 1), cv2.FONT_HERSHEY_DUPLEX, escala, (0, 0, 0), grosor)
    cv2.putText(frame, texto, (x, y), cv2.FONT_HERSHEY_DUPLEX, escala, color, grosor, cv2.LINE_AA)


def dibujar_carita(
    frame: np.ndarray,
    cx: int,
    cy: int,
    radio: int,
    emocion: str,
    frame_i: int = 0,
    conf: float = 0.0,
) -> None:
    """Carita cartoon grande, una expresión por emoción."""
    r = max(16, int(radio * escala_pulso(frame_i, conf)))
    color = color_emocion(emocion)
    # Halo + cara
    cv2.circle(frame, (cx, cy), int(r * 1.18), _oscurecer(color, 0.35), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), r, color, -1, cv2.LINE_AA)
    cv2.circle(frame, (cx - r // 3, cy - r // 3), max(2, r // 6), _aclarar(color, 0.5), -1, cv2.LINE_AA)

    tinta = (35, 35, 40)
    ojo_dx, ojo_y = int(r * 0.36), int(cy - r * 0.18)
    ojo_r = max(2, int(r * 0.10))

    if emocion == "happy":
        for dx in (-ojo_dx, ojo_dx):
            cv2.ellipse(frame, (cx + dx, ojo_y), (ojo_r + 2, ojo_r), 0, 180, 360, tinta, 2, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, int(cy + r * 0.12)), (int(r * 0.52), int(r * 0.40)), 0, 10, 170, tinta, 3, cv2.LINE_AA)
        cv2.ellipse(frame, (cx - int(r * 0.62), int(cy + r * 0.16)), (int(r * 0.12), int(r * 0.07)), 0, 0, 360, _aclarar(color, 0.2), -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx + int(r * 0.62), int(cy + r * 0.16)), (int(r * 0.12), int(r * 0.07)), 0, 0, 360, _aclarar(color, 0.2), -1, cv2.LINE_AA)
    elif emocion == "angry":
        for dx in (-ojo_dx, ojo_dx):
            cv2.circle(frame, (cx + dx, ojo_y + 2), ojo_r, tinta, -1, cv2.LINE_AA)
        cv2.line(frame, (cx - ojo_dx - ojo_r, ojo_y - int(r * 0.34)), (cx - ojo_dx + ojo_r, ojo_y - int(r * 0.20)), tinta, 3, cv2.LINE_AA)
        cv2.line(frame, (cx + ojo_dx - ojo_r, ojo_y - int(r * 0.20)), (cx + ojo_dx + ojo_r, ojo_y - int(r * 0.34)), tinta, 3, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, int(cy + r * 0.46)), (int(r * 0.40), int(r * 0.24)), 0, 200, 340, tinta, 3, cv2.LINE_AA)
    elif emocion == "sad":
        for dx in (-ojo_dx, ojo_dx):
            cv2.circle(frame, (cx + dx, ojo_y + 3), ojo_r, tinta, -1, cv2.LINE_AA)
        cv2.line(frame, (cx - ojo_dx - ojo_r, ojo_y - int(r * 0.14)), (cx - ojo_dx + ojo_r, ojo_y - int(r * 0.30)), tinta, 3, cv2.LINE_AA)
        cv2.line(frame, (cx + ojo_dx - ojo_r, ojo_y - int(r * 0.30)), (cx + ojo_dx + ojo_r, ojo_y - int(r * 0.14)), tinta, 3, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, int(cy + r * 0.54)), (int(r * 0.34), int(r * 0.22)), 0, 200, 340, tinta, 3, cv2.LINE_AA)
        # lagrimita
        cv2.ellipse(frame, (cx - ojo_dx, ojo_y + int(r * 0.34)), (max(1, r // 14), max(2, r // 9)), 0, 0, 360, (255, 200, 120), -1, cv2.LINE_AA)
    elif emocion == "surprise":
        for dx in (-ojo_dx, ojo_dx):
            cv2.circle(frame, (cx + dx, ojo_y), ojo_r + 3, BLANCO, -1, cv2.LINE_AA)
            cv2.circle(frame, (cx + dx, ojo_y), max(2, ojo_r - 1), tinta, -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, int(cy + r * 0.34)), (int(r * 0.20), int(r * 0.26)), 0, 0, 360, tinta, 3, cv2.LINE_AA)
        for ang in range(0, 360, 45):
            if 30 < ang < 150:  # los rayos hacia abajo pisarían la etiqueta
                continue
            x0 = cx + int(math.cos(math.radians(ang)) * r * 1.22)
            y0 = cy + int(math.sin(math.radians(ang)) * r * 1.22)
            x1 = cx + int(math.cos(math.radians(ang)) * r * 1.42)
            y1 = cy + int(math.sin(math.radians(ang)) * r * 1.42)
            cv2.line(frame, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
    elif emocion == "neutral":
        for dx in (-ojo_dx, ojo_dx):
            cv2.circle(frame, (cx + dx, ojo_y), max(2, ojo_r - 1), tinta, -1, cv2.LINE_AA)
        cv2.line(frame, (cx - int(r * 0.32), int(cy + r * 0.34)), (cx + int(r * 0.32), int(cy + r * 0.34)), tinta, 3, cv2.LINE_AA)
    else:  # indeciso
        for dx in (-ojo_dx, ojo_dx):
            cv2.circle(frame, (cx + dx, ojo_y), ojo_r, tinta, -1, cv2.LINE_AA)
        cv2.line(frame, (cx - int(r * 0.28), int(cy + r * 0.34)), (cx + int(r * 0.28), int(cy + r * 0.30)), tinta, 3, cv2.LINE_AA)
        _texto(frame, "?", cx + int(r * 0.95), cy - int(r * 0.55), 0.9, BLANCO, 2, True)


def dibujar_barras(
    frame: np.ndarray,
    probs: np.ndarray | None,
    emocion: str,
    x: int,
    y: int,
    ancho: int = 250,
) -> None:
    """Mini tablero con la probabilidad de cada una de las 5 clases."""
    alto_fila = 30
    panel(frame, x, y, x + ancho, y + alto_fila * len(CLASES_MODELO) + 34)
    _texto(frame, "PROBABILIDADES", x + 14, y + 26, 0.52, (200, 220, 255), 1)
    for i, clase in enumerate(CLASES_MODELO):
        fila_y = y + 34 + i * alto_fila
        valor = float(probs[i]) if probs is not None and i < len(probs) else 0.0
        activa = clase == emocion
        color = color_emocion(clase)
        _texto(
            frame,
            ETIQUETAS_ES.get(clase, clase)[:9],
            x + 14,
            fila_y + 16,
            0.45,
            BLANCO if activa else (170, 170, 175),
            2 if activa else 1,
        )
        barra_x0, barra_x1 = x + 110, x + ancho - 16
        cv2.rectangle(frame, (barra_x0, fila_y + 3), (barra_x1, fila_y + 17), (70, 70, 76), -1, cv2.LINE_AA)
        relleno = int((barra_x1 - barra_x0) * max(0.0, min(1.0, valor)))
        if relleno > 2:
            cv2.rectangle(frame, (barra_x0, fila_y + 3), (barra_x0 + relleno, fila_y + 17), color, -1, cv2.LINE_AA)


class Hud:
    """Estado de la animación: racha, confeti, FPS y pulso."""

    def __init__(self, ancho: int = 300) -> None:
        self.ancho = ancho
        self.emocion: str = "indeciso"
        self.racha_inicio: float | None = None
        self.racha: float = 0.0
        self.mejor_racha: float = 0.0
        self.particulas: list[list[float]] = []
        self._rng = random.Random(7)
        self._marcas: collections.deque[float] = collections.deque(maxlen=20)
        self._frames = 0

    def _fps_actual(self) -> float:
        self._marcas.append(cv2.getTickCount() / cv2.getTickFrequency())
        if len(self._marcas) < 2:
            return 0.0
        transcurrido = self._marcas[-1] - self._marcas[0]
        return (len(self._marcas) - 1) / transcurrido if transcurrido > 0 else 0.0

    def _confeti(self, cx: int, cy: int, emocion: str) -> None:
        """Estalla arriba de la cabeza, no en la cara."""
        color = color_emocion(emocion)
        for _ in range(26):
            self.particulas.append(
                [
                    float(cx + self._rng.randint(-60, 60)),
                    float(cy),
                    self._rng.uniform(-3.6, 3.6),
                    self._rng.uniform(-8.5, -3.5),
                    float(self._rng.randint(12, 22)),
                    color,
                ]
            )

    def _mover_particulas(self, frame: np.ndarray) -> None:
        vivas: list[list[float]] = []
        for p in self.particulas:
            p[0] += p[2]
            p[1] += p[3]
            p[3] += 0.45  # gravedad
            p[4] -= 0.6
            if p[4] <= 0 or p[1] > frame.shape[0]:
                continue
            cv2.circle(frame, (int(p[0]), int(p[1])), max(1, int(p[4] / 4)), p[5], -1, cv2.LINE_AA)
            vivas.append(p)
        self.particulas = vivas

    def dibujar(
        self,
        frame: np.ndarray,
        caja: tuple[int, int, int, int] | None,
        emocion: str,
        conf: float,
        probs: np.ndarray | None,
        ahora: float,
    ) -> None:
        frame_i = self._frames
        self._frames += 1
        if emocion != self.emocion:
            if emocion != "indeciso" and conf >= 0.70 and caja is not None:
                self._confeti(
                    caja[0] + caja[2] // 2, max(0, caja[1] - 10), emocion
                )
            self.emocion = emocion
            self.racha_inicio = None
        if emocion != "indeciso":
            if self.racha_inicio is None:
                self.racha_inicio = ahora
            self.racha = ahora - self.racha_inicio
            self.mejor_racha = max(self.mejor_racha, self.racha)
        else:
            self.racha_inicio = None

        self._mover_particulas(frame)

        # Caja de la cara: esquinas tipo visor, en el color de la emoción.
        if caja is not None:
            x, y, w, h = caja
            color = color_emocion(emocion)
            largo = max(10, min(w, h) // 4)
            for (px, py, dx, dy) in (
                (x, y, 1, 1),
                (x + w, y, -1, 1),
                (x, y + h, 1, -1),
                (x + w, y + h, -1, -1),
            ):
                cv2.line(frame, (px, py), (px + dx * largo, py), color, 3, cv2.LINE_AA)
                cv2.line(frame, (px, py), (px, py + dy * largo), color, 3, cv2.LINE_AA)

            # Carita grande al costado de la cara (o adentro si no hay lugar).
            radio = int(min(w, h) * 0.42)
            cx = x + w + radio + 24
            cy = y + radio + 16
            if cx + radio * 1.7 > frame.shape[1]:
                cx = max(radio + 10, x - radio - 24)
            dibujar_carita(frame, cx, cy, radio, emocion, frame_i, conf)

            # Etiqueta grande + porcentaje, con el ancho del texto.
            etiqueta = ETIQUETAS_ES.get(emocion, emocion).upper()
            (ancho_texto, alto_texto), _ = cv2.getTextSize(
                etiqueta, cv2.FONT_HERSHEY_DUPLEX, 0.72, 2
            )
            medio = max(ancho_texto, 74) // 2 + 14
            panel(
                frame,
                cx - medio,
                cy + radio + 10,
                cx + medio,
                cy + radio + 12 + alto_texto + 26,
                0.58,
            )
            _texto(frame, etiqueta, cx, cy + radio + 14 + alto_texto, 0.72, BLANCO, 2, True)
            _texto(
                frame,
                texto_confianza(conf),
                cx,
                cy + radio + 22 + alto_texto + 14,
                0.52,
                color_emocion(emocion),
                2,
                True,
            )

        # Racha (gamificación): cuánto sostuvo la misma emoción.
        if self.racha >= 0.5:
            panel(frame, 20, 20, 268, 78)
            _texto(frame, "RACHA", 36, 48, 0.5, (200, 220, 255), 1)
            _texto(frame, f"{self.racha:4.1f}s", 36, 70, 0.9, color_emocion(emocion), 2)
            _texto(frame, f"mejor {self.mejor_racha:.1f}s", 150, 68, 0.45, (190, 190, 195), 1)

        # Tablero de barras, abajo a la izquierda.
        alto = frame.shape[0]
        dibujar_barras(frame, probs, emocion, 20, alto - 34 * len(CLASES_MODELO) - 74, min(self.ancho, frame.shape[1] // 3))

        # FPS y ayuda, arriba a la derecha.
        _texto(frame, f"{self._fps_actual():4.0f} fps", frame.shape[1] - 110, 34, 0.55, (200, 220, 255), 1)
        _texto(frame, "q para salir", frame.shape[1] - 150, frame.shape[0] - 16, 0.45, (190, 190, 195), 1)


def dibujar_carita_legacy(frame: np.ndarray, x: int, y: int, w: int, h: int, emocion: str) -> None:
    """Compatibilidad: dibuja la carita a partir de la caja de la cara."""
    radio = max(16, min(w, h) // 5)
    cx = x + w + radio + 12
    cy = y + radio + 8
    if cx + radio * 1.6 >= frame.shape[1]:
        cx = max(radio + 8, x - radio - 12)
    dibujar_carita(frame, cx, cy, radio, emocion)
