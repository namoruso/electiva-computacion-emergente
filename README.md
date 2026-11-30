# Clasificador Perros vs Gatos — Clase 2

CNN entrenada desde cero sobre el dataset Cats vs Dogs (Keras / TensorFlow).
Sigue la arquitectura de las diapositivas: `Conv2D 32 → 64 → 128 + MaxPooling +
Flatten + Dense + Sigmoid`, con lotes de `(32, 180, 180, 3)`.

El objetivo del equipo es **medir** tres optimizaciones, una por integrante, y
comparar resultados en `resultados.csv`.

## Archivos

| Archivo | Para qué sirve |
| --- | --- |
| `entrenar.py` | Descarga el dataset, entrena y guarda el modelo + métricas |
| `predecir.py` | Predice sobre fotos nuevas y calcula el % de error |
| `untitled0.py` | Notebook de la Clase 1 (referencia del tutorial de Keras) |
| `resultados.csv` | Evidencia comparativa (se genera al entrenar y **sí** se commitea) |
| `.gitignore` | Excluye `data/`, `modelos/`, `__pycache__/`, etc. |

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Uso

```bash
# Entrenamiento base (10 epochs, batch 32)
python entrenar.py

# Fotos trampa: registra el % de error contra la etiqueta esperada
python predecir.py trampa/*.jpg --esperado perro
```

Si hay un solo modelo en `modelos/`, `predecir.py` lo usa automáticamente.
Con varios, indica cuál: `--modelo modelos/xxx.keras`.

## Ramas del equipo

Cada rama parte de `main` y contiene **un solo commit** con una optimización.
El nombre de la rama describe el contenido, no a la persona.

| Rama | Integrante | Qué agrega | Flag |
| --- | --- | --- | --- |
| `feat/augmentacion-datos` | 1 | Volteo, rotación y zoom | `--augment` |
| `feat/dropout-regularizacion` | 2 | `Dropout(0.5)` sobre la densa | `--dropout 0.5` |
| `feat/mobilenet-transfer` | 3 | MobileNetV2 de ImageNet congelada | `--arquitectura mobilenet` |

Reparto sugerido según las diapositivas 17-18: el integrante 1 también se
encarga de las 3 fotos trampa y de llenar la tabla de errores.

## Convención de commits y ramas

Formato: `tipo(alcance): descripción en imperativo`.

| Tipo | Cuándo usarlo |
| --- | --- |
| `feat` | Agrega funcionalidad (una optimización nueva) |
| `fix` | Corrige un error (ej. una imagen corrupta rompía el entrenamiento) |
| `docs` | Solo documentación (`README.md`) |
| `refactor` | Reordena código sin cambiar el resultado |
| `chore` | Configuración: `.gitignore`, dependencias, estructura |

Ramas: `tipo/descripcion-corta`, todo en minúsculas y con guiones.
Ejemplos correctos: `feat/augmentacion-datos`, `fix/imagenes-corruptas`,
`docs/tabla-de-resultados`. Incorrecto: `rama-maria`, `prueba2`, `cambios`.

Commits de este proyecto:

```
feat(train): agregar augmentacion de datos (flip, rotacion y zoom)
feat(model): agregar dropout 0.5 en la capa densa
feat(model): usar MobileNetV2 preentrenada (transfer learning)
```

## Cómo aporta cada compañera

El repo se comparte con `equipo.bundle` (un solo archivo de pocos KB con todas
las ramas) o por el remoto de GitHub. Pasos:

```bash
# 1. Obtener el repositorio
#    Opcion A: desde el archivo que les pasan (no depende de GitHub)
git clone equipo.bundle electiva
cd electiva
git remote set-url origin https://github.com/namoruso/electiva-computacion-emergente.git

#    Opcion B: desde GitHub, si las ramas ya estan publicadas
# git clone https://github.com/namoruso/electiva-computacion-emergente.git
# cd electiva

# 2. Entrar a SU rama
git switch feat/augmentacion-datos

# 3. Configurar su identidad y reclamar el commit
git config user.name  "Nombre Apellido"
git config user.email "correo@ejemplo.com"
git commit --amend --reset-author --no-edit

# 4. Probar que corre
python entrenar.py --augment

# 5. Publicar la rama
git push -u origin feat/augmentacion-datos
```

`--reset-author` reescribe el autor y el committer del commit con la
configuración de Git de la compañera. Debe hacerse **antes** del primer push;
si la rama ya estaba publicada, se usa `git push --force-with-lease`.

Si además modifican el código, el commit va aparte:

```bash
git add entrenar.py
git commit -m "feat(train): subir rotacion a 0.2 tras probar resultados"
```

## Integrar en `main`

Cada rama se mergea con `--no-ff` para que el commit quede visible:

```bash
git switch main
git pull
git merge --no-ff feat/augmentacion-datos \
  -m "feat(train): integrar augmentacion de datos"
```

### Conflictos esperados

Las tres ramas tocan las mismas cuatro zonas, así que al mergear la segunda
aparece un conflicto de una línea en cada una. **Siempre se dejan ambos
cambios**:

```python
# 1. Firma de la función
def cnn_simple(
    augment: bool = False, dropout: float = 0.0
) -> keras.Model:

# 2. Argumentos de la linea de comandos
parser.add_argument("--augment", action="store_true")
parser.add_argument("--dropout", type=float, default=0.0)

# 3. Selección del modelo
modelo = cnn_simple(args.augment, args.dropout)

# 4. Fila de resultados
"augment": args.augment,
"dropout": args.dropout,
```

Luego `git add entrenar.py` y `git merge --continue`. La tercera rama repite el
mismo patrón con `--arquitectura`:

```python
parser.add_argument(
    "--arquitectura", choices=["cnn", "mobilenet"], default="cnn"
)

if args.arquitectura == "mobilenet":
    modelo = mobilenet()
else:
    modelo = cnn_simple(args.augment, args.dropout)

"arquitectura": args.arquitectura,
```

Nota: la rama de MobileNetV2 no aplica dropout ni augmentación (cada
experimento se corre en su propia rama). Si quieren combinarlos, ese es un
commit `fix` perfecto:

```bash
git switch -c fix/mobilenet-con-regularizacion
# pasar augment y dropout a mobilenet()
git commit -m "fix(model): aplicar augmentacion y dropout tambien en MobileNetV2"
```

## Entregable (semana 3)

- [ ] Enlace del repositorio del equipo.
- [ ] 3 commits de optimización, uno por integrante (`git log --oneline --graph`).
- [ ] `.gitignore` activo (no se suben `data/` ni `modelos/`).
- [ ] `resultados.csv` con las tres corridas comparadas.
- [ ] Captura de las 3 fotos trampa con su % de error.
