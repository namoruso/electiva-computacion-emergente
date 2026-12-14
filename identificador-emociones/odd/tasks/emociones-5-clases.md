# Emociones: modelo de 5 clases preciso

El demo pasa de 7 clases a **5** (enojo, feliz, neutral, triste, sorpresa) y se
reentrena midiendo métricas por clase, porque hoy solo produce `neutral`/`angry`
en vivo aunque el `val_accuracy` del checkpoint viejo sea 0.594.

## Specs

- **S1.** El modelo del demo predice exactamente 5 clases, en este orden:
  `angry, happy, neutral, sad, surprise`. El índice de salida es la posición en
  `CLASES_MODELO`.
- **S2.** "Precisa" se mide, no se afirma: `entrenar.py` reporta accuracy global,
  recall por clase y matriz de confusión sobre el test set, y guarda esos
  números en `resultados.csv`.
- **S3.** El dataset sigue siendo FER-2013 con sus 7 carpetas; el recorte a 5
  clases lo define el código (`CLASES_MODELO`), no `descargar_dataset.sh` ni
  `preparar_dataset.py`.
- **S4.** `camara.py` y `predecir.py` mapean índices con `CLASES_MODELO`; se
  mantienen `--modelo`, el autodetect de cámara y `--detector`.
- **S5.** El checkpoint de 7 clases no se pierde: se conserva como
  `modelos/cnn_emociones_7clases.keras` (ignorado por git).
- **S6.** `entrenar.py` conserva `--epochs`, `--data`, `--salida`, `--patience`.

## Tasks

| ID | Spec | Ruta | Estado |
| --- | --- | --- | --- |
| T1 | S3 | dataset FER-2013 en `data/` | en curso |
| T2 | S1, S4 | `emociones.py`, `entrenar.py`, `camara.py`, `predecir.py`, tests | pendiente |
| T3 | S2 | métricas por clase + `resultados.csv` en `entrenar.py` | pendiente |
| T4 | S2 | pilot corto y medición real | pendiente |
| T5 | S1, S2 | run final largo | pendiente |
| T6 | S4 | verificación en vivo con las 5 expresiones + README | pendiente |

## Log

- **L1** (usuario): "Necesito ayuda para ejecutar el siguiente programa:"
- **L2** (usuario): "Listo apaga la terminal porque hay que hacer modificaciones
  porque cuesta mucho para que detecte diversos estados"
- **L3** (usuario): eligió "Estabilidad temporal" + "Detección de rostro más
  robusta" como focos.
- **L4** (usuario): "Sí, hice todas las expresiones" y el objetivo es
  "que detecte esas 5 y ya pero que sea precisa".
- **E1** (evidencia): guiado de 5 expresiones con el checkpoint de 7 clases →
  solo aparecen `neutral`/`angry`, 0% en 4 de 5 rondas; YuNet detectó cara en
  100% de los frames.
- **E2** (evidencia): `camara.py` ecualizaba el histograma y `entrenar.py` no;
  alineado y cubierto por `tests/test_preprocesado.py`.
