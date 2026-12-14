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

# Spanish labels for the webcam overlay.
ETIQUETAS_ES = {
    "angry": "Enojo",
    "disgust": "Disgusto",
    "fear": "Miedo",
    "happy": "Feliz",
    "neutral": "Neutral",
    "sad": "Triste",
    "surprise": "Sorpresa",
}

IMAGE_SIZE = (48, 48)
NUM_CLASES = len(EMOCIONES)
