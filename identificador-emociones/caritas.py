"""Draw simple face icons with OpenCV (no emoji-font dependency)."""

from __future__ import annotations

import cv2
import numpy as np

from emociones import ETIQUETAS_ES


def _boca(canvas: np.ndarray, emocion: str, cx: int, cy: int, r: int) -> None:
    """Mouth shape per emotion."""
    color = (40, 40, 40)
    if emocion == "happy":
        cv2.ellipse(canvas, (cx, cy + r // 5), (r // 2, r // 3), 0, 20, 160, color, 2)
    elif emocion == "sad":
        cv2.ellipse(canvas, (cx, cy + r // 2), (r // 2, r // 3), 0, 200, 340, color, 2)
    elif emocion == "surprise":
        cv2.ellipse(canvas, (cx, cy + r // 3), (r // 5, r // 4), 0, 0, 360, color, 2)
    elif emocion == "angry":
        cv2.line(canvas, (cx - r // 2, cy + r // 3), (cx + r // 2, cy + r // 4), color, 2)
    elif emocion == "fear":
        cv2.ellipse(canvas, (cx, cy + r // 3), (r // 3, r // 5), 0, 0, 360, color, 1)
    elif emocion == "disgust":
        cv2.line(canvas, (cx - r // 3, cy + r // 3), (cx + r // 2, cy + r // 4), color, 2)
    else:  # neutral
        cv2.line(canvas, (cx - r // 3, cy + r // 3), (cx + r // 3, cy + r // 3), color, 2)


def dibujar_carita(frame: np.ndarray, x: int, y: int, w: int, h: int, emocion: str) -> None:
    """Draw a face icon + Spanish label next to the detected face box."""
    r = max(18, min(w, h) // 5)
    cx = x + w + r + 12
    cy = y + r + 8
    if cx + r + 8 >= frame.shape[1]:
        cx = max(r + 8, x - r - 12)

    # Badge background
    cv2.circle(frame, (cx, cy), r + 4, (255, 255, 255), -1)
    cv2.circle(frame, (cx, cy), r + 4, (80, 80, 80), 2)
    cv2.circle(frame, (cx, cy), r, (180, 220, 255), -1)

    # Eyes
    eye_y = cy - r // 4
    cv2.circle(frame, (cx - r // 3, eye_y), max(2, r // 8), (40, 40, 40), -1)
    cv2.circle(frame, (cx + r // 3, eye_y), max(2, r // 8), (40, 40, 40), -1)

    # Angry brows
    if emocion == "angry":
        cv2.line(
            frame,
            (cx - r // 2, eye_y - r // 4),
            (cx - r // 8, eye_y - r // 8),
            (40, 40, 40),
            2,
        )
        cv2.line(
            frame,
            (cx + r // 8, eye_y - r // 8),
            (cx + r // 2, eye_y - r // 4),
            (40, 40, 40),
            2,
        )

    _boca(frame, emocion, cx, cy, r)

    etiqueta = ETIQUETAS_ES.get(emocion, emocion)
    (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    tx = max(0, min(cx - tw // 2, frame.shape[1] - tw - 4))
    ty = min(frame.shape[0] - 8, cy + r + th + 10)
    cv2.rectangle(frame, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 6), (0, 0, 0), -1)
    cv2.putText(
        frame,
        etiqueta,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
