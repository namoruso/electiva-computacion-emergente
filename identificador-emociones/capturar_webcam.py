"""Captura frames etiquetados de tu propia webcam para ajustar el modelo.

El modelo de FER-2013 anda bien en fotos de FER-2013 y flojo en una webcam
cualquiera. Este script guarda frames tuyos con el mismo encuadre y la misma
normalización que usa `camara.py` (`roi_fer` + `normalizar_estadisticas`, 48x48)
en `data/webcam/<clase>/`, listos para `ajustar_webcam.py`.

Uso:
    python capturar_webcam.py                      # ronda guiada de las 5 clases
    python capturar_webcam.py --solo sad --rondas 3 --segundos 10
    python capturar_webcam.py --refuerzo sad,happy

Consejos que cambian el resultado:
  - exagerá la expresión (el modelo aprendió caras marcadas de FER-2013);
  - luz de frente, cara grande en el cuadro;
  - equilibrá las clases: si una queda con muchos menos frames, el ajuste la
    sacrifica (fue el caso de `neutral`).
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import time

import cv2

import camara
from emociones import CLASES_MODELO, ETIQUETAS_ES

PISTAS = {
    "angry": "ENOJO: ceño fruncido, boca apretada, mirada dura",
    "happy": "FELIZ: sonrisa marcada, mostrando dientes",
    "neutral": "NEUTRAL: cara relajada, mirada al frente",
    "sad": "TRISTE: comisuras abajo, mirada baja, sin abrir los ojos",
    "surprise": "SORPRESA: ojos y boca bien abiertos",
}
DESTINO = pathlib.Path("data/webcam")


def guardar(clave: str, gris, caja) -> bool:
    """Guarda el recorte tal como lo verá el modelo al predecir."""
    if caja is None:
        return False
    roi = camara.roi_fer(gris, *caja)
    if roi.size == 0:
        return False
    pequeño = cv2.resize(camara.normalizar_estadisticas(roi), camara.IMAGE_SIZE)
    carpeta = DESTINO / clave
    carpeta.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(carpeta / f"{len(list(carpeta.glob('*.png'))):04d}.png"), pequeño)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Captura frames propios etiquetados")
    parser.add_argument(
        "--solo", nargs="*", default=None, help="Clases a capturar (default: las 5)"
    )
    parser.add_argument("--rondas", type=int, default=1, help="Rondas por clase")
    parser.add_argument("--segundos", type=float, default=8.0, help="Duración por ronda")
    parser.add_argument("--prep", type=float, default=15.0, help="Cuenta atrás inicial")
    parser.add_argument("--camara", type=int, default=None)
    args = parser.parse_args()

    clases = [c for c in (args.solo or CLASES_MODELO) if c in CLASES_MODELO]
    if not clases:
        raise SystemExit(f"Clases inválidas. Opciones: {', '.join(CLASES_MODELO)}")

    detector = camara.DetectorCaras("auto")
    cap, indice = camara.abrir_camara(args.camara)
    plan = ", ".join(f"{ETIQUETAS_ES[c].upper()}" for c in clases * args.rondas)
    print(f"Cámara {indice}. Cuenta atrás {args.prep:.0f}s; después: {plan}")

    t0 = time.time()
    while time.time() - t0 < args.prep:
        ok, frame = cap.read()
        if ok:
            cv2.putText(frame, "PREPARATE...", (30, 60), 0, 1.2, (0, 255, 255), 3)
            cv2.imshow("Captura", frame)
        cv2.waitKey(1)

    totales: collections.Counter[str] = collections.Counter()
    for _ in range(args.rondas):
        for clave in clases:
            t0, n, guardados = time.time(), 0, 0
            while time.time() - t0 < args.segundos:
                ok, frame = cap.read()
                if not ok:
                    break
                n += 1
                gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                caja = detector.detectar(gris)
                if caja is not None:
                    x, y, w, h = caja
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 255), 2)
                    if n % 2 == 0 and guardar(clave, gris, caja):
                        guardados += 1
                cv2.putText(frame, PISTAS[clave], (20, 40), 0, 0.6, (0, 255, 0), 2)
                cv2.putText(
                    frame, f"{ETIQUETAS_ES[clave].upper()} +{guardados}", (20, 80), 0, 1.0, (0, 255, 255), 3
                )
                cv2.imshow("Captura", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    cap.release()
                    cv2.destroyAllWindows()
                    raise SystemExit("Captura cancelada.")
            totales[clave] += guardados
            print(f"{ETIQUETAS_ES[clave]:9s} +{guardados}")

    cap.release()
    cv2.destroyAllWindows()
    print("\nFrames por clase:")
    for clase in CLASES_MODELO:
        total = len(list((DESTINO / clase).glob("*.png")))
        print(f"  {clase:9s} {total}")
    print("\nSiguiente paso: python ajustar_webcam.py")


if __name__ == "__main__":
    main()
