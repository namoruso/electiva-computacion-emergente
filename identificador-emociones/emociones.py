"""Shared labels and input size for the FER-2013 emotion CNN."""

# Folder names must match the Kaggle FER-2013 train/test layout.
EMOCIONES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]

# Clases que predice el modelo del demo: subconjunto acordado de FER-2013.
# El índice de salida del modelo (softmax) ES la posición en esta lista, así que
# `entrenar.py` y los scripts de inferencia tienen que usar el mismo orden.
CLASES_MODELO = [
    "angry",
    "happy",
    "neutral",
    "sad",
    "surprise",
]

# Spanish labels for the webcam overlay.
ETIQUETAS_ES = {
    "angry": "Enojo",
    "disgust": "Disgusto",
    "fear": "Miedo",
    "happy": "Feliz",
    "neutral": "Neutral",
    "sad": "Triste",
    "surprise": "Sorpresa",
    # No es una clase del modelo: es "no me animo a afirmar una emoción".
    "indeciso": "Indeciso",
}

IMAGE_SIZE = (48, 48)
NUM_CLASES = len(CLASES_MODELO)
