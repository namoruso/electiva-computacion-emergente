<!-- Slide number: 1 -->
UJAP · INGENIERÍA EN COMPUTACIÓN · EPC 10303 · SEMANA 2
Del Código a la Arquitectura: IA, CNNs y el Ecosistema Real
De tecnologías disruptivas a estables, anatomía del modelo Perros vs. Gatos y taller práctico en laboratorio.

Prof. María García · Bloque 7:15 AM – 9:40 AM (145 min)

<!-- Slide number: 2 -->
HOJA DE RUTA · 145 MINUTOS
Cuatro bloques de teoría y código en vivo

7:15 – 7:40
7:40 – 8:15
8:15 – 8:55
8:55 – 9:40
Disrupción vs. Estabilidad
Mapa Mental de la IA
Radiografía Perros y Gatos
Laboratorio Competitivo
Tecnologías que pasaron a ser estándar.
De Machine Learning hasta LLMs.
Tensores, Keras y capas CNN.
Git, trampas y optimización CNN.

<!-- Slide number: 3 -->
BLOQUE 1 · EVOLUCIÓN TECNOLÓGICA
De locura disruptiva a commodity invisible
2

3

1

Disruptiva
Estable / Madura

Emergente
Quiebra modelos de negocio tradicionales.
Infraestructura estándar como la electricidad.
Experimental, costosa e inestable.

Regla de ingeniería: cuando una tecnología deja de ser noticia, se vuelve requisito mínimo en tu CV.

<!-- Slide number: 4 -->
BLOQUE 1 · CASOS REALES
5 disrupciones históricas hoy estables

| Tecnología | Pico Disruptivo | Qué destruyó | Estado en 2026 |
| --- | --- | --- | --- |
| Cloud & Contenedores | 2006 – 2015 | Servidores físicos propios | Estándar base |
| APIs REST & Microservicios | 2010 – 2016 | Software monolítico cerrado | Pegamento universal |
| Big Data (Hadoop / Spark) | 2008 – 2016 | Bases relacionales aisladas | Motor silencioso |
| Blockchain & Smart Contracts | 2015 – 2021 | Intermediarios financieros | Nicho maduro |
| IoT & Computación Móvil | 2007 – 2016 | Hardware desconectado | Commodity cotidiano |

<!-- Slide number: 5 -->
BLOQUE 2 · DE LO BÁSICO A LO AVANZADO
Por qué la IA rompe la ingeniería clásica

MACHINE LEARNING
SOFTWARE TRADICIONAL
Datos + Respuestas = Reglas
Datos + Reglas = Respuestas
Probabilístico: Entrega confianza porcentual, no certezas.
Determinista: Misma entrada produce salida idéntica.
Inductivo: Aprende patrones ocultos desde ejemplos.
Explícito: El humano programa cada condición.
Límite: Falla ante imágenes o lenguaje natural.
Poder: Generaliza sobre datos nunca vistos.

<!-- Slide number: 6 -->
BLOQUE 2 · TAXONOMÍA TÉCNICA
De Machine Learning a LLMs sin confusiones

NIVEL 2
NIVEL 3 · VISIÓN
NIVEL 4 · LENGUAJE
NIVEL 1
Deep Learning
CNN
Transformers & LLM
Machine Learning
Redes neuronales multicapa inspiradas en el cerebro.
Redes convolucionales especializadas en matrices visuales.
Atención masiva entrenada sobre billones de tokens.
Algoritmos estadísticos sobre datos tabulares.

<!-- Slide number: 7 -->
BLOQUE 2 · PROFUNDIZACIÓN Y CASOS DE USO
Cada nivel en profundidad: mecánica y ejemplos

| Nivel | Mecánica clave | Stack / Herramientas | Ejemplo real en ingeniería |
| --- | --- | --- | --- |
| 1. Machine Learning | Extracción manual de features | scikit-learn, XGBoost | Detectar fraude bancario o churn |
| 2. Deep Learning | Perceptrones densos (MLP) | Keras, TensorFlow, PyTorch | Predecir demanda eléctrica o series |
| 3. CNN (Visión) | Convoluciones 2D + Pooling | Conv2D, MobileNetV2, YOLO | Perros vs. gatos o rayos X médicos |
| 4. Transformers & LLM | Self-Attention paralelo | HuggingFace, LangChain, APIs | GPT, Gemini, RAG documental |

<!-- Slide number: 8 -->
BLOQUE 2 · ARQUITECTURAS ESPECIALIZADAS
CNN vs. LLM: ¿Cuándo usar cada bestia?

| Dimensión | CNN (Perros y Gatos) | LLM (GPT, Gemini, Llama) |
| --- | --- | --- |
| Entrada principal | Tensores 3D de píxeles (RGB) | Secuencias discretas de tokens |
| Operación matemática | Filtros convolucionales espaciales | Self-Attention (producto punto Q·K·V) |
| Tamaño típico | 1M – 50M parámetros | 7B – 1T+ parámetros |
| Ejecución práctica | Entrenable en PC del laboratorio | Consumo vía API o Fine-Tuning |

<!-- Slide number: 9 -->
BLOQUE 3 · ECOSISTEMA DE INGENIERÍA
Las 4 capas del stack que usaron en Clase 1

![image.png](Picture5.jpg)

![image.png](Picture6.jpg)

![image.png](Picture7.jpg)

![image.png](Picture8.jpg)
NumPy & PIL
TensorFlow
Keras
Matplotlib & Git
Álgebra lineal y decodificación de imágenes.
Motor C++/CUDA de autodiferenciación y tensores.
API de alto nivel para ensamblar capas.
Diagnóstico visual y control de experimentos.

<!-- Slide number: 10 -->
BLOQUE 3 · ANATOMÍA PERROS VS. GATOS
La red nunca ve un perro: ve un tensor
(32, 180, 180, 3)
Batch Size × Alto × Ancho × Canales RGB = 3,110,400 números por lote
Normalizar píxeles de [0, 255] a [0.0, 1.0] evita que los gradientes exploten durante el entrenamiento.

<!-- Slide number: 11 -->
BLOQUE 3 · CONCEPTOS FUNDAMENTALES
¿Qué es una capa y qué es una CNN?

ARQUITECTURA VISUAL
BLOQUE DE CONSTRUCCIÓN
¿Qué es una CNN?
¿Qué es una Capa (Layer)?
Convolutional Neural Network: Red diseñada para datos con topología espacial.
Función matemática: Recibe un tensor y aplica pesos aprendibles.
Kernels deslizantes: Escanea zonas locales preservando cercanía entre píxeles.
Transformación: Extrae representaciones más abstractas en cada paso.
Jerarquía visual: Bordes simples → formas → objetos completos.
Encadenamiento: La salida de una capa alimenta la siguiente.

<!-- Slide number: 12 -->
BLOQUE 3 · ANATOMÍA PASO A PASO
¿Qué es una Convolución 2D (Conv2D)?

INTUICIÓN VISUAL
MAPA DE CARACTERÍSTICAS
Una linterna escaneando la foto
De píxeles crudos a rasgos
Kernel (Filtro): Pequeña matriz (ej. 3×3) que busca un patrón específico.
32 filtros = 32 lentes: Uno detecta bordes verticales, otro curvas, otro pelaje.
Producto punto: Multiplica filtro por píxeles y suma el resultado.
Activación ReLU: Apaga valores negativos y resalta coincidencias fuertes.
¿Por qué 2D?: Se desliza en dos ejes: ancho (X) y alto (Y).
Resultado: Produce un nuevo mapa resaltando dónde apareció cada rasgo.

<!-- Slide number: 13 -->
BLOQUE 3 · FUNCIONES DE ACTIVACIÓN
¿Qué es ReLU y por qué la red la necesita?

¿POR QUÉ ES CLAVE EN KERAS?
RECTIFIED LINEAR UNIT
Rompe la linealidad
f(x) = max(0, x)
Sin activación: 100 capas seguidas equivalen a una sola ecuación lineal.
Filtro de ruido: Apaga neuronas irrelevantes (valores negativos) en cada capa.
Si el valor es negativo, devuelve 0. Si es positivo, lo deja pasar intacto.
Velocidad: Derivada trivial (0 o 1) que acelera el entrenamiento frente a Sigmoid.

<!-- Slide number: 14 -->
BLOQUE 3 · VOCABULARIO SIN MISTERIOS
¿Qué es Pooling y los términos clave de Keras?

MAXPOOLING2D
EPOCH & BATCH
STRIDE & PADDING
FLATTEN & DENSE
Resumen espacial
Ritmo de estudio
Paso y relleno
De 2D a decisión
Toma bloques 2×2 y conserva solo el píxel más alto.
Vueltas completas al dataset y fotos por actualización.
Cuántos píxeles salta el filtro y ceros en bordes.
Convierte la matriz en vector para votar la clase.

<!-- Slide number: 15 -->
BLOQUE 3 · FLUJO INTERNO EN KERAS
¿Qué hace cada bloque de capas?

1. Conv2D + ReLU

32 → 64 → 128 filtros
Detecta bordes, texturas, orejas y hocicos mediante filtros deslizantes.

2. MaxPooling2D

Reduce 75% píxeles
Comprime el mapa espacial a la mitad conservando rasgos dominantes.

3. Flatten + Dense + Sigmoid

p ∈ [0.0, 1.0]
Aplana rasgos y calcula probabilidad final entre 0 (Gato) y 1 (Perro).

<!-- Slide number: 16 -->
BLOQUE 3 · MECÁNICA DEL APRENDIZAJE
¿Por qué entrenar tarda y consume tanta RAM?

Forward Pass
Backprop + Adam
Binary Crossentropy
Multiplica millones de pesos por los píxeles.
Ajusta cada peso usando derivadas parciales.
Mide qué tan grave fue el error.

<!-- Slide number: 17 -->
BLOQUE 4 · RETO PRÁCTICO 1 (15 MINUTOS)
Rompan su modelo de Perros y Gatos

Instrucciones en su PC
DIAGNÓSTICO CLAVE
Paso 1: Abran el notebook de Keras de la Clase 1.
Overfitting en acción
Paso 2: Descarguen 3 fotos trampa (perro disfrazado, chihuahua/muffin, foto oscura).
Cuando la red memoriza el fondo de las fotos de entrenamiento en lugar de aprender la anatomía del animal.
Paso 3: Ejecuten model.predict() y registren el porcentaje de error.

<!-- Slide number: 18 -->
BLOQUE 4 · RETO PRÁCTICO 2 (30 MINUTOS)
Tunea la CNN en equipo (1 commit por persona)

INTEGRANTE 1
INTEGRANTE 2
INTEGRANTE 3
Data Augmentation
Regularización Dropout
Transfer Learning
Rotación, zoom y volteo horizontal aleatorio.
Apagar 50% de neuronas densas para evitar memoria.
Reutilizar MobileNetV2 preentrenada en ImageNet.

<!-- Slide number: 19 -->
PRÓXIMA PARADA · SEMANA 3 Y NOTA 1 (SEMANA 4)
No basta con correr código: hay que entender cada tensor.
Entregable antes de Semana 3: enlace del repositorio del equipo con los 3 commits de optimización y su archivo .gitignore activo.