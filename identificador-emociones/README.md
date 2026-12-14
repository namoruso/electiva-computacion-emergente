# Identificador de emociones

CNN en Keras/TensorFlow entrenada sobre **FER-2013**, con demo en vivo por la
webcam de la laptop (OpenCV). Misma idea que `clasificador-perros-y-gatos/`:
entrenar → guardar modelo → usar.

Detecta **5 emociones** y dibuja una **carita** + etiqueta en español junto al
rostro: enojo, feliz, neutral, triste, sorpresa. Son 5 y no las 7 de FER-2013
porque `disgust` (436 imágenes de train) y `fear` solo aportaban confusión; el
recorte se define en `CLASES_MODELO` (`emociones.py`). El dataset sigue teniendo
las 7 carpetas: no hace falta reordenarlo.

Cuando el modelo no está seguro de ninguna clase, el demo muestra
**Indeciso** en lugar de inventar una emoción.

## Archivos

| Archivo | Para qué sirve |
| --- | --- |
| `entrenar.py` | Entrena la CNN y guarda `modelos/cnn_emociones.keras` |
| `capturar_webcam.py` | Captura frames etiquetados de tu cámara a `data/webcam/` |
| `ajustar_webcam.py` | Ajusta fino el modelo a tu cámara con esos frames, verificando que no rompa FER-2013 |
| `camara.py` | Webcam en vivo (pulsa `q` para salir) |
| `predecir.py` | Predice sobre fotos estáticas |
| `emociones.py` | Clases del dataset, clases del modelo (`CLASES_MODELO`) y etiquetas |
| `caritas.py` | Dibujo de caritas (OpenCV, sin fuentes emoji) |
| `tests/` | Tests de estabilidad temporal, preprocesado y clases (`python -m unittest discover -s tests -t .`) |
| `modelos/face_detection_yunet_2023mar.onnx` | Detector de caras YuNet (~230 KB, se baja solo la primera vez) |
| `resultados.csv` | Métricas de entrenamiento, incluido recall por clase (se genera al entrenar) |

## Dataset (FER-2013)

Imágenes 48×48 en escala de grises. `data/` está en `.gitignore`.

### Automático (recomendado)

```bash
chmod +x descargar_dataset.sh
./descargar_dataset.sh
# o: python3 preparar_dataset.py   # si el zip ya está en data/_download/
```

Eso deja:

```text
data/
  train/<angry|disgust|fear|happy|neutral|sad|surprise>/*.png
  test/<…>/*.png
```

(~28 709 train / 7 178 test). Mirror usado: Hugging Face `huantran2004/FER2013`
(mismo CSV del challenge original). Alternativa manual: Kaggle
[msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013).

## Instalación

Necesitás **Python 3.11 o más nuevo**. Con 3.9 (el de macOS) pip instala keras
3.10 y el checkpoint actual no se puede cargar: falla con
`GlorotUniform ... unexpected keyword argument 'input_axes'`.

```bash
cd identificador-emociones
python3.13 -m venv .venv          # cualquier 3.11+ sirve
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Uso rápido (otra laptop — sin reentrenar)

El repo incluye `modelos/cnn_emociones.keras`. Con **Python 3.11+** y webcam:

```bash
git clone https://github.com/namoruso/electiva-computacion-emergente.git
cd electiva-computacion-emergente/identificador-emociones
python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python camara.py                 # q para salir
```

No hace falta bajar FER-2013 ni entrenar para probar la cámara.

### Permisos de cámara (macOS)

La primera vez macOS pide permiso. Tiene que ejecutarse desde **Terminal.app**
(o iTerm) y con la app habilitada en *Ajustes del Sistema › Privacidad y
seguridad › Cámara*. OpenCV no espera la respuesta del diálogo: si te lo negó o
lo cerraste, corré el script otra vez. Las terminales embebidas en apps que no
declaran `NSCameraUsageDescription` (por ejemplo Gentle Shell) no pueden abrir la
cámara: macOS mata el proceso.

### Opciones de `camara.py`
```bash
python camara.py                 # YuNet + histéresis por defecto
python camara.py --detector haar # detector clásico (respaldo sin el .onnx)
python camara.py --entrada 0.5 --salida 0.3   # más exigente / menos indeciso
python camara.py --ventana 12    # promedio más largo = etiqueta más estable
python camara.py --ecualizar     # normaliza contraste (se aparta del entrenamiento)
python camara.py --cada 5        # infiere 1 de cada 5 frames si la CPU sufre
```

## Uso completo (entrenar de cero)

```bash
# 0) Dataset (una vez)
./descargar_dataset.sh

# 1) Entrenar (5 clases: angry, happy, neutral, sad, surprise)
python entrenar.py              # 40 epochs por defecto, early stopping
python entrenar.py --epochs 40 --patience 8   # run largo

# 2) Webcam
python camara.py

# 3) Fotos sueltas
python predecir.py foto.jpg
```

El entrenamiento imprime **recall por clase** y la **matriz de confusión** del
test set, no solo accuracy: con FER-2013 desbalanceado un `val_accuracy` alto
puede esconder una clase que el modelo nunca acierta. Esos números quedan en
`resultados.csv`.

## Ajuste a tu webcam (recomendado para la demo)

El modelo de FER-2013 se mide bien en FER-2013 (71% sobre 5 clases) pero en una
webcam en vivo rinde mucho menos: son fotos posadas, con otra luz y otro
encuadre. La solución es ajustarlo fino con frames tuyos.

```bash
# 1) Captura guiada: seguí los carteles que aparecen en la ventana (1 vez)
python capturar_webcam.py                 # ~4 minutos, guarda en data/webcam/
python capturar_webcam.py --solo sad --rondas 3   # reforzar una clase floja

# 2) Ajuste fino (segundos en CPU)
python ajustar_webcam.py                  # sube de LR bajo, congela las primeras capas
python ajustar_webcam.py --refuerzo angry=1.8,sad=1.6 --epochs 15

# 3) Demo con el modelo ajustado
python camara.py --modelo modelos/webcam/cnn_emociones.keras
```

Resultados medidos en este proyecto (misma persona, misma cámara):

| Ronda | FER-2013 solo | Ajustado |
| --- | --- | --- |
| feliz | 40% | **65%** |
| enojo | 65% | 50% (empata con feliz) |
| sorpresa | 65% | **83%** |
| triste | 0% | **57%** |
| neutral | 71% | **95%** |
| promedio | 28% | **70%** |

**Contrapartida honesta:** el ajuste se especializa en tu cara y tu luz. En la
medición sobre FER-2013 baja el recall de `neutral` (70% → 22%), porque el modelo
empieza a llamar «neutral» como «triste» en las fotos del dataset. Por eso el
script **no sobrescribe** `modelos/cnn_emociones.keras` cuando eso pasa: guarda el
ajuste en `modelos/webcam/` y deja intacto el modelo general que se distribuye.
Regla de decisión en `elegir_destino()`, cubierta por `tests/test_ajuste_webcam.py`.

Sin capturar datos, el demo igual funciona: requiere luz frontal y expresiones
marcadas.

Accuracy típica en FER-2013 con esta CNN pequeña: ~60–70%. Es normal; el
dataset es ruidoso y está desbalanceado (`disgust` tiene pocas muestras).

## Tiempo de entrenamiento (orientativo)

Modelo chico (48×48, 3 bloques Conv). Con **16 GB RAM** y **4 GB VRAM**:

| Hardware | ~por epoch | 15 epochs |
| --- | --- | --- |
| GPU 4 GB (drivers OK) | 1–3 min | **~20–45 min** |
| Solo CPU | 5–15 min | **~1.5–4 h** |

La VRAM de 4 GB sobra para este tamaño; el cuello de botella suele ser el
disco/CPU al cargar imágenes. Si `nvidia-smi` falla, TensorFlow cae a CPU.

## Referencias

- Dataset: [FER-2013 en Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)
- Proyectos similares: [atulapra/Emotion-detection](https://github.com/atulapra/Emotion-detection),
  [HitkarMiglani/Face-Emotion-Recognition-in-Python-using-CNN](https://github.com/HitkarMiglani/Face-Emotion-Recognition-in-Python-using-CNN)
