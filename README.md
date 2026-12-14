# Detector de Emociones Faciales con Inteligencia Artificial

Proyecto completo y **listo para usar** de detección y clasificación de emociones faciales en Python, compatible con **imágenes estáticas** y **cámara web en tiempo real** (con soporte nativo para macOS).

El modelo ya está **entrenado y verificado** (`emotion_model.pth`), por lo que puedes ejecutar directamente los scripts de detección sin tener que volver a entrenar.

---

## 1. Inicio Rápido (Usar el modelo ya entrenado)

Abre la terminal en la carpeta del proyecto (`emotion-detector-ai`) y ejecuta:

### Paso 1: Activar el entorno virtual

```bash
cd emotion-detector-ai
source .venv/bin/activate
```

### Paso 2: Probar con la cámara web en tiempo real

```bash
python detect_webcam.py
```

- Presiona la tecla **`q`** o **`ESC`** para cerrar la ventana limpiamente.
- **Nota para macOS:** Si es la primera vez que usas la cámara desde la terminal, macOS te pedirá permiso. Si no aparece la ventana de permisos, actívalo en:
  *Ajustes del Sistema -> Privacidad y seguridad -> Cámara -> habilitar tu aplicación de Terminal*.

### Paso 3: Probar con una imagen estática

```bash
# Usando la imagen de prueba incluida en el proyecto
python detect_image.py test_face.jpg

# Usando cualquier foto tuya y eligiendo el archivo de salida
python detect_image.py ruta/a/tu_foto.jpg --output mi_resultado.jpg
```

El script guardará la imagen con el recuadro sobre cada rostro, la emoción predicha y el porcentaje de confianza (por ejemplo, `test_face_resultado.jpg`).

---

## 2. Explicación Sencilla de la Arquitectura (Guía para tu Exposición)

El sistema funciona como un **pipeline en dos pasos**, combinando Visión por Computadora clásica con Deep Learning:

```text
Imagen / Video  ──►  [1. OpenCV Haar Cascade]  ──►  Recorte del rostro
                                                           │
                                                           ▼
Emoción + %     ◄──  [2. MobileNetV2 (PyTorch)] ◄──  Preprocesamiento (96x96)
```

### Paso 1: Detección del rostro (OpenCV Haar Cascade)
Antes de adivinar una emoción, la IA necesita saber **dónde está la cara** dentro de la foto o el video. Para esto usamos `haarcascade_frontalface_default.xml` de OpenCV, un detector rápido que escanea la imagen en escala de grises buscando patrones faciales (ojos, nariz, contorno) y nos devuelve el rectángulo `(x, y, ancho, alto)` de cada rostro.

### Paso 2: Clasificación de la emoción (MobileNetV2 + Transfer Learning)
Una vez recortado el rostro, lo pasamos por nuestra **Red Neuronal Convolucional (CNN)**:

1. **¿Por qué MobileNetV2?**
   Es una arquitectura moderna creada por Google diseñada para ser **muy ligera y rápida** (ideal para funcionar en tiempo real en la CPU de una laptop sin necesitar una GPU costosa), manteniendo una excelente capacidad para extraer rasgos visuales.

2. **¿Qué es Transfer Learning (Aprendizaje por Transferencia)?**
   Entrenar una red neuronal desde cero requiere millones de imágenes y días de cómputo. Con Transfer Learning tomamos MobileNetV2 **preentrenado en ImageNet** (más de 1 millón de imágenes): sus primeras capas ya saben detectar bordes, curvas y texturas. Nosotros solo reemplazamos su capa final por un nuevo clasificador con **5 salidas**:
   - `Enojado`
   - `Feliz`
   - `Neutral`
   - `Sorprendido`
   - `Triste`

3. **Entrenamiento en 2 etapas (visible en `training_metrics.png`):**
   - **Etapa 1 — Calentamiento (Épocas 1 a 4):** Congelamos las capas base de MobileNetV2 y entrenamos únicamente el nuevo clasificador final (`Dropout 30% + Capa Lineal`). Aquí la precisión en validación alcanza ~37%.
   - **Etapa 2 — Fine-Tuning / Ajuste fino (Épocas 5 a 14):** Descongelamos los bloques convolucionales profundos (bloques 10 al 18) con una tasa de aprendizaje baja (`3e-4` con decaimiento coseno). Esto permite que la red adapte sus filtros específicamente a expresiones humanas (sonrisas, ceño fruncido, cejas levantadas). En la gráfica `training_metrics.png` (línea naranja punteada) se observa claramente el salto inmediato en precisión y la caída de la pérdida.

4. **Preprocesamiento y Data Augmentation:**
   - **Dataset balanceado:** Se extrajeron **5,000 imágenes** del dataset público **FER2013** (`AutumnQiu/fer2013` en Hugging Face): **800 imágenes por clase para entrenamiento** (4,000) y **200 por clase para validación** (1,000), evitando sesgos hacia emociones más frecuentes.
   - **Escala de grises a 3 canales:** Como FER2013 está en blanco y negro, convertimos cada rostro a escala de grises replicada en 3 canales tanto al entrenar como al predecir. Así la IA no se confunde con cambios de color de la iluminación en una cámara web real.
   - **Aumento de datos (Data Augmentation):** Durante el entrenamiento aplicamos volteo horizontal, rotaciones leves (±12°), zoom/desplazamiento y variaciones de brillo/contraste para que la red aprenda a generalizar en lugar de memorizar.
   - **Softmax:** En inferencia, las 5 salidas numéricas de la red pasan por la función *Softmax*, que las convierte en probabilidades que suman 100% (el porcentaje de confianza mostrado en pantalla).

### Resultados obtenidos del entrenamiento

| Métrica | Valor obtenido | Referencia |
| :--- | :---: | :--- |
| Precisión al azar (5 clases) | 20.00% | Línea base |
| Precisión final en entrenamiento | 68.65% | 4,000 imágenes |
| **Mejor precisión en validación** | **58.70%** | 1,000 imágenes no vistas (consenso humano en FER2013 ≈ 65%) |
| Prueba en foto externa (`test_face.jpg`) | **Feliz (99.63%)** | Rostro detectado y clasificado correctamente |

![Métricas de entrenamiento](training_metrics.png)

---

## 3. Estructura de Archivos del Proyecto

Todos los scripts de Python están comentados en español paso a paso para servirte como guion explicativo:

```text
emotion-detector-ai/
├── .venv/                   # Entorno virtual de Python 3.12 con todas las librerías listas
├── requirements.txt         # Lista exacta de dependencias instaladas
├── prepare_data.py          # Fase 2: Descarga FER2013 y crea el dataset balanceado en data/
├── data/                    # Imágenes organizadas en data/train/ y data/val/ (5,000 imágenes)
├── train.py                 # Fase 3: Entrenamiento MobileNetV2 (Transfer Learning + Fine-Tuning)
├── emotion_model.pth        # Modelo neuronal ya entrenado y listo para usar
├── labels.json              # Mapeo índice numérico -> nombre de la emoción en español
├── training_metrics.png     # Gráfica de precisión y pérdida por época (apoyo visual)
├── detect_image.py          # Fase 4A: Inferencia sobre imágenes estáticas
├── detect_webcam.py         # Fase 4B: Inferencia en tiempo real con cámara web
├── test_face.jpg            # Imagen de prueba incluida
├── test_face_resultado.jpg  # Resultado verificado de detect_image.py sobre test_face.jpg
└── README.md                # Esta documentación
```

---

## 4. Comandos Opcionales (Reentrenamiento)

No necesitas ejecutar estos pasos porque el modelo ya está entrenado, pero si deseas experimentar cambiando parámetros (por ejemplo, más imágenes o más épocas):

```bash
source .venv/bin/activate

# 1. Volver a descargar y organizar el dataset balanceado
python prepare_data.py

# 2. Volver a entrenar el modelo y regenerar emotion_model.pth y training_metrics.png
python train.py
```
