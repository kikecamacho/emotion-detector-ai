"""
================================================================================
FASE 3: ENTRENAMIENTO DEL MODELO CON TRANSFER LEARNING (train.py)
================================================================================
Este script entrena una Red Neuronal Convolucional (CNN) para reconocer 5
emociones faciales (Enojado, Feliz, Neutral, Sorprendido y Triste) usando
Transfer Learning con la arquitectura MobileNetV2 preentrenada en ImageNet.

¿Qué es Transfer Learning (Aprendizaje por Transferencia)?
En lugar de enseñar a una red neuronal desde cero a reconocer bordes, texturas y
formas (lo cual requeriría millones de imágenes y días de cómputo), tomamos una
red ya entrenada (MobileNetV2) que "ya sabe ver" y adaptamos sus capas finales
para especializarla en expresiones faciales.

Estrategia de entrenamiento en 2 etapas:
  1. Etapa 1 (Extracción de características): Congelamos las capas base de
     MobileNetV2 y entrenamos solo el clasificador final para que aprenda a
     separar nuestras 5 emociones sin destruir el conocimiento previo.
  2. Etapa 2 (Fine-Tuning / Ajuste fino): Descongelamos los bloques profundos
     superiores de MobileNetV2 y entrenamos con una tasa de aprendizaje baja
     para afinar las características específicamente a rostros y expresiones.

Archivos que genera este script al terminar:
  - emotion_model.pth     : Pesos del mejor modelo entrenado.
  - labels.json           : Mapeo entre índice numérico y nombre de la emoción.
  - training_metrics.png  : Gráfica de precisión y pérdida por época.
================================================================================
"""

import json
import os
from pathlib import Path
import random
import time

# Configuramos Matplotlib en modo sin ventana gráfica ('Agg') para guardar la imagen
# directamente en disco sin abrir ventanas emergentes durante el entrenamiento.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


# ==============================================================================
# 1. HIPERPARÁMETROS Y RUTAS DEL PROYECTO
# ==============================================================================

DIRECTORIO_BASE = Path(__file__).resolve().parent
DIRECTORIO_DATOS = DIRECTORIO_BASE / "data"
RUTA_MODELO = DIRECTORIO_BASE / "emotion_model.pth"
RUTA_ETIQUETAS = DIRECTORIO_BASE / "labels.json"
RUTA_GRAFICA = DIRECTORIO_BASE / "training_metrics.png"

# Semilla fija para reproducibilidad de experimentos
SEMILLA = 42

# Tamaño de entrada para MobileNetV2 (96x96 conserva todo el detalle de FER2013
# 48x48 y permite entrenar y ejecutar inferencia en tiempo real muy rápido en CPU)
TAMANO_IMAGEN = 96

# Tamaño de lote (cuántas imágenes procesa la red antes de actualizar sus pesos)
BATCH_SIZE = 32

# Épocas de entrenamiento: 4 de calentamiento + 10 de ajuste fino = 14 épocas
EPOCAS_CALENTAMIENTO = 4
EPOCAS_FINE_TUNING = 10

# Tasas de aprendizaje (Learning Rate)
LR_CALENTAMIENTO = 1e-3
LR_FINE_TUNING = 3e-4

# Normalización estándar de ImageNet (requerida por MobileNetV2 preentrenado)
MEDIA_IMAGENET = [0.485, 0.456, 0.406]
DESV_IMAGENET = [0.229, 0.224, 0.225]


# ==============================================================================
# 2. UTILIDADES DE REPRODUCIBILIDAD Y HARDWARE
# ==============================================================================

def fijar_semilla(semilla: int):
    """Fija las semillas aleatorias de Python, NumPy y PyTorch."""
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


def seleccionar_dispositivo():
    """
    Detecta automáticamente el mejor hardware disponible:
    GPU NVIDIA (CUDA), GPU Apple Silicon (MPS) o procesador (CPU).
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ==============================================================================
# 3. PREPROCESAMIENTO Y AUMENTO DE DATOS (DATA AUGMENTATION)
# ==============================================================================

def crear_dataloaders():
    """
    Define las transformaciones de entrada y carga los conjuntos de entrenamiento
    y validación desde data/train y data/val.

    Nota clave sobre escala de grises a 3 canales:
    El dataset FER2013 contiene rostros en blanco y negro. Al convertir todas las
    imágenes a escala de grises replicada en 3 canales (RGB) tanto en entrenamiento
    como en inferencia, logramos que el modelo sea inmune a cambios de color de
    iluminación (luz cálida/fría) cuando usemos la cámara web real.
    """
    # Transformaciones de ENTRENAMIENTO: incluyen Data Augmentation para crear
    # variaciones sintéticas de cada rostro y evitar que el modelo memorice (overfitting).
    transformacion_train = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((TAMANO_IMAGEN, TAMANO_IMAGEN)),
        transforms.RandomHorizontalFlip(p=0.5),             # Espejo horizontal
        transforms.RandomRotation(degrees=12),              # Inclinación leve de cabeza
        transforms.RandomAffine(
            degrees=0,
            translate=(0.08, 0.08),                         # Pequeños desplazamientos
            scale=(0.92, 1.08),                             # Zoom leve (+/- 8%)
        ),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Cambios de luz
        transforms.ToTensor(),
        transforms.Normalize(mean=MEDIA_IMAGENET, std=DESV_IMAGENET),
    ])

    # Transformaciones de VALIDACIÓN: solo redimensionado y normalización (sin azar)
    transformacion_val = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((TAMANO_IMAGEN, TAMANO_IMAGEN)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEDIA_IMAGENET, std=DESV_IMAGENET),
    ])

    ruta_train = DIRECTORIO_DATOS / "train"
    ruta_val = DIRECTORIO_DATOS / "val"
    if not ruta_train.exists() or not ruta_val.exists():
        raise FileNotFoundError(
            "No se encontraron las carpetas data/train y data/val. "
            "Ejecuta primero 'python prepare_data.py'."
        )

    dataset_train = datasets.ImageFolder(root=ruta_train, transform=transformacion_train)
    dataset_val = datasets.ImageFolder(root=ruta_val, transform=transformacion_val)

    # ImageFolder ordena las carpetas alfabéticamente y asigna un índice 0..N-1
    clases = dataset_train.classes
    print(f"[INFO] Clases detectadas ({len(clases)}): {clases}")
    print(f"[INFO] Imágenes de entrenamiento: {len(dataset_train)}")
    print(f"[INFO] Imágenes de validación:    {len(dataset_val)}")

    loader_train = DataLoader(
        dataset_train,
        batch_size=BATCH_SIZE,
        shuffle=True,   # Mezclamos en cada época para mejor aprendizaje
        num_workers=0,
    )
    loader_val = DataLoader(
        dataset_val,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    return loader_train, loader_val, clases


# ==============================================================================
# 4. ARQUITECTURA DE LA RED NEURONAL (MOBILENETV2 + TRANSFER LEARNING)
# ==============================================================================

def construir_modelo(num_clases: int):
    """
    Descarga MobileNetV2 con pesos preentrenados en ImageNet y reemplaza su
    última capa clasificadora (originalmente de 1000 objetos) por una nueva
    cabeza de clasificación de 5 emociones con Dropout para regularización.
    """
    pesos = models.MobileNet_V2_Weights.DEFAULT
    modelo = models.mobilenet_v2(weights=pesos)

    # Congelamos todas las capas extractoras de características para la Etapa 1
    for parametro in modelo.features.parameters():
        parametro.requires_grad = False

    # Reemplazamos la capa clasificadora final
    caracteristicas_entrada = modelo.classifier[1].in_features  # 1280 canales
    modelo.classifier = nn.Sequential(
        nn.Dropout(p=0.3),  # Apaga aleatoriamente 30% de neuronas para evitar sobreajuste
        nn.Linear(caracteristicas_entrada, num_clases),
    )
    return modelo


def descongelar_para_fine_tuning(modelo, bloque_inicial: int = 10):
    """
    Descongela los bloques convolucionales superiores de MobileNetV2 (desde el
    bloque 10 hasta el 18) para permitir el ajuste fino (Fine-Tuning) de rasgos
    de alto nivel como ojos, cejas y boca.
    """
    for indice, capa in enumerate(modelo.features):
        if indice >= bloque_inicial:
            for parametro in capa.parameters():
                parametro.requires_grad = True


# ==============================================================================
# 5. BUCLE DE ENTRENAMIENTO Y EVALUACIÓN POR ÉPOCA
# ==============================================================================

def entrenar_una_epoca(modelo, loader, criterio, optimizador, dispositivo):
    """Ejecuta una pasada completa sobre el conjunto de entrenamiento."""
    modelo.train()  # Activa Dropout y actualización de BatchNorm
    perdida_acumulada = 0.0
    aciertos = 0
    total = 0

    for imagenes, etiquetas in loader:
        imagenes = imagenes.to(dispositivo)
        etiquetas = etiquetas.to(dispositivo)

        # 1. Reiniciar gradientes de la iteración anterior
        optimizador.zero_grad()

        # 2. Propagación hacia adelante (Forward Pass): obtener predicciones
        salidas = modelo(imagenes)
        perdida = criterio(salidas, etiquetas)

        # 3. Retropropagación (Backward Pass): calcular cómo ajustar cada peso
        perdida.backward()

        # 4. Actualizar los pesos de la red neuronal
        optimizador.step()

        # Registrar métricas del lote
        tamano_lote = imagenes.size(0)
        perdida_acumulada += perdida.item() * tamano_lote
        predicciones = salidas.argmax(dim=1)
        aciertos += (predicciones == etiquetas).sum().item()
        total += tamano_lote

    return perdida_acumulada / total, aciertos / total


def evaluar_modelo(modelo, loader, criterio, dispositivo):
    """Evalúa el modelo sobre imágenes de validación sin modificar pesos."""
    modelo.eval()  # Desactiva Dropout y congela estadísticas de BatchNorm
    perdida_acumulada = 0.0
    aciertos = 0
    total = 0

    with torch.no_grad():  # Ahorra memoria y tiempo al no calcular gradientes
        for imagenes, etiquetas in loader:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)

            salidas = modelo(imagenes)
            perdida = criterio(salidas, etiquetas)

            tamano_lote = imagenes.size(0)
            perdida_acumulada += perdida.item() * tamano_lote
            predicciones = salidas.argmax(dim=1)
            aciertos += (predicciones == etiquetas).sum().item()
            total += tamano_lote

    return perdida_acumulada / total, aciertos / total


# ==============================================================================
# 6. GUARDADO DE ETIQUETAS Y GRÁFICA DE MÉTRICAS PARA EL VIDEO EXPLICATIVO
# ==============================================================================

def guardar_etiquetas(clases):
    """Guarda el diccionario índice -> emoción en labels.json."""
    mapeo = {str(idx): nombre for idx, nombre in enumerate(clases)}
    with open(RUTA_ETIQUETAS, "w", encoding="utf-8") as archivo:
        json.dump(mapeo, archivo, ensure_ascii=False, indent=2)
    print(f"[OK] Mapeo de etiquetas guardado en: {RUTA_ETIQUETAS}")


def graficar_metricas(historial, epoca_inicio_finetuning: int):
    """
    Genera y guarda 'training_metrics.png' con las curvas de precisión y pérdida
    de entrenamiento y validación, ideal como apoyo visual para presentaciones.
    """
    epocas = range(1, len(historial["train_acc"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    fig.suptitle(
        "Entrenamiento del Detector de Emociones (MobileNetV2 - Transfer Learning)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # --- Subgráfica 1: Precisión (Accuracy) ---
    ax1.plot(
        epocas,
        [v * 100 for v in historial["train_acc"]],
        marker="o",
        linewidth=2,
        color="#2563EB",
        label="Entrenamiento",
    )
    ax1.plot(
        epocas,
        [v * 100 for v in historial["val_acc"]],
        marker="s",
        linewidth=2,
        color="#10B981",
        label="Validación",
    )
    ax1.axvline(
        x=epoca_inicio_finetuning - 0.5,
        color="#F59E0B",
        linestyle="--",
        linewidth=1.5,
        label="Inicio Fine-Tuning",
    )
    ax1.set_title("Precisión por Época (%)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Precisión (%)")
    ax1.set_ylim(0, 100)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right")

    # --- Subgráfica 2: Pérdida (Loss) ---
    ax2.plot(
        epocas,
        historial["train_loss"],
        marker="o",
        linewidth=2,
        color="#EF4444",
        label="Entrenamiento",
    )
    ax2.plot(
        epocas,
        historial["val_loss"],
        marker="s",
        linewidth=2,
        color="#8B5CF6",
        label="Validación",
    )
    ax2.axvline(
        x=epoca_inicio_finetuning - 0.5,
        color="#F59E0B",
        linestyle="--",
        linewidth=1.5,
        label="Inicio Fine-Tuning",
    )
    ax2.set_title("Pérdida (Cross-Entropy Loss) por Época", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Pérdida")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(RUTA_GRAFICA, dpi=150)
    plt.close(fig)
    print(f"[OK] Gráfica de métricas guardada en: {RUTA_GRAFICA}")


# ==============================================================================
# 7. FLUJO PRINCIPAL DE ENTRENAMIENTO
# ==============================================================================

def main():
    inicio_total = time.time()
    fijar_semilla(SEMILLA)

    dispositivo = seleccionar_dispositivo()
    print(f"[INFO] Dispositivo de cómputo seleccionado: {dispositivo}")

    # 1. Cargar datasets y guardar mapeo de etiquetas
    loader_train, loader_val, clases = crear_dataloaders()
    guardar_etiquetas(clases)

    # 2. Construir el modelo MobileNetV2 preentrenado
    modelo = construir_modelo(num_clases=len(clases)).to(dispositivo)

    # Función de pérdida Cross-Entropy con suavizado de etiquetas (label_smoothing)
    # para mejorar la generalización y calibrar mejor los porcentajes de confianza.
    criterio = nn.CrossEntropyLoss(label_smoothing=0.05)

    historial = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    mejor_val_acc = 0.0
    total_epocas = EPOCAS_CALENTAMIENTO + EPOCAS_FINE_TUNING

    # --------------------------------------------------------------------------
    # ETAPA 1: CALENTAMIENTO (Solo entrenamos la cabeza clasificadora)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"ETAPA 1/2: Extracción de características ({EPOCAS_CALENTAMIENTO} épocas)")
    print("=" * 70)

    optimizador = torch.optim.AdamW(
        modelo.classifier.parameters(),
        lr=LR_CALENTAMIENTO,
        weight_decay=1e-4,
    )

    for epoca in range(1, EPOCAS_CALENTAMIENTO + 1):
        t0 = time.time()
        train_loss, train_acc = entrenar_una_epoca(
            modelo, loader_train, criterio, optimizador, dispositivo
        )
        val_loss, val_acc = evaluar_modelo(modelo, loader_val, criterio, dispositivo)
        duracion = time.time() - t0

        historial["train_loss"].append(train_loss)
        historial["train_acc"].append(train_acc)
        historial["val_loss"].append(val_loss)
        historial["val_acc"].append(val_acc)

        marcador = ""
        if val_acc > mejor_val_acc:
            mejor_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": modelo.state_dict(),
                    "class_names": clases,
                    "img_size": TAMANO_IMAGEN,
                    "best_val_acc": mejor_val_acc,
                },
                RUTA_MODELO,
            )
            marcador = "  [MEJOR MODELO GUARDADO]"

        print(
            f"Época {epoca:02d}/{total_epocas} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:5.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:5.2f}% | "
            f"Tiempo: {duracion:4.1f}s{marcador}",
            flush=True,
        )

    # --------------------------------------------------------------------------
    # ETAPA 2: FINE-TUNING (Descongelamos bloques profundos de MobileNetV2)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"ETAPA 2/2: Fine-Tuning de capas superiores ({EPOCAS_FINE_TUNING} épocas)")
    print("=" * 70)

    descongelar_para_fine_tuning(modelo, bloque_inicial=10)
    parametros_entrenables = [p for p in modelo.parameters() if p.requires_grad]

    optimizador = torch.optim.AdamW(
        parametros_entrenables,
        lr=LR_FINE_TUNING,
        weight_decay=1e-4,
    )
    # Scheduler coseno: reduce suavemente el learning rate conforme avanzan las épocas
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizador, T_max=EPOCAS_FINE_TUNING, eta_min=1e-5
    )

    for paso in range(1, EPOCAS_FINE_TUNING + 1):
        epoca = EPOCAS_CALENTAMIENTO + paso
        t0 = time.time()
        train_loss, train_acc = entrenar_una_epoca(
            modelo, loader_train, criterio, optimizador, dispositivo
        )
        val_loss, val_acc = evaluar_modelo(modelo, loader_val, criterio, dispositivo)
        scheduler.step()
        duracion = time.time() - t0

        historial["train_loss"].append(train_loss)
        historial["train_acc"].append(train_acc)
        historial["val_loss"].append(val_loss)
        historial["val_acc"].append(val_acc)

        marcador = ""
        if val_acc > mejor_val_acc:
            mejor_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": modelo.state_dict(),
                    "class_names": clases,
                    "img_size": TAMANO_IMAGEN,
                    "best_val_acc": mejor_val_acc,
                },
                RUTA_MODELO,
            )
            marcador = "  [MEJOR MODELO GUARDADO]"

        print(
            f"Época {epoca:02d}/{total_epocas} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:5.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:5.2f}% | "
            f"Tiempo: {duracion:4.1f}s{marcador}",
            flush=True,
        )

    # 3. Generar gráfica de entrenamiento
    graficar_metricas(historial, epoca_inicio_finetuning=EPOCAS_CALENTAMIENTO + 1)

    tiempo_total = time.time() - inicio_total
    print("\n" + "=" * 70)
    print("ENTRENAMIENTO COMPLETADO CON ÉXITO")
    print(f"  Mejor precisión en validación: {mejor_val_acc * 100:.2f}%")
    print(f"  Tiempo total:                  {tiempo_total / 60:.2f} minutos")
    print(f"  Modelo guardado en:            {RUTA_MODELO}")
    print(f"  Etiquetas guardadas en:        {RUTA_ETIQUETAS}")
    print(f"  Gráfica guardada en:           {RUTA_GRAFICA}")
    print("=" * 70)


if __name__ == "__main__":
    main()
