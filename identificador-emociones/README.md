# Identificador de emociones

CNN en Keras/TensorFlow entrenada sobre **FER-2013**, con demo en vivo por la
webcam de la laptop (OpenCV). Misma idea que `clasificador-perros-y-gatos/`:
entrenar → guardar modelo → usar.

Detecta 7 emociones y dibuja una **carita** + etiqueta en español junto al
rostro: enojo, disgusto, miedo, feliz, neutral, triste, sorpresa.

## Archivos

| Archivo | Para qué sirve |
| --- | --- |
| `entrenar.py` | Entrena la CNN y guarda `modelos/cnn_emociones.keras` |
| `camara.py` | Webcam en vivo (pulsa `q` para salir) |
| `predecir.py` | Predice sobre fotos estáticas |
| `emociones.py` | Nombres de clases compartidos |
| `caritas.py` | Dibujo de caritas (OpenCV, sin fuentes emoji) |
| `resultados.csv` | Métricas de entrenamiento (se genera al entrenar) |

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

```bash
cd identificador-emociones
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Uso rápido (otra laptop — sin reentrenar)

El repo incluye `modelos/cnn_emociones.keras`. Con Python 3.10+ y webcam:

```bash
git clone https://github.com/namoruso/electiva-computacion-emergente.git
cd electiva-computacion-emergente/identificador-emociones
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python camara.py                 # q para salir
```

No hace falta bajar FER-2013 ni entrenar para probar la cámara.

## Uso completo (entrenar de cero)

```bash
# 0) Dataset (una vez)
./descargar_dataset.sh

# 1) Entrenar
python entrenar.py              # 15 epochs por defecto
python entrenar.py --epochs 40 --patience 8   # run largo con early stopping

# 2) Webcam
python camara.py

# 3) Fotos sueltas
python predecir.py foto.jpg
```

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
