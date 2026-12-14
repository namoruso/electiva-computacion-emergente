# Electiva — Computación Emergente

Course repo with one folder per project/class deliverable.

## Projects

| Folder | Description |
| --- | --- |
| [`clasificador-perros-y-gatos/`](clasificador-perros-y-gatos/) | CNN dogs vs cats: train, predict, team branches |
| [`identificador-emociones/`](identificador-emociones/) | CNN FER-2013 + webcam emotion faces (OpenCV) |

## Quick start — dogs vs cats

```bash
cd clasificador-perros-y-gatos
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python entrenar.py
```

## Quick start — emotions (webcam, pretrained model included)

```bash
cd identificador-emociones
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python camara.py
```

To retrain from scratch, download FER-2013 with `./descargar_dataset.sh` and run `python entrenar.py` (see that folder’s README).
