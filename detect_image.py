"""
================================================================================
FASE 4 (PARTE A): DETECCIÓN DE EMOCIONES EN IMÁGENES ESTÁTICAS (detect_image.py)
================================================================================
Este script realiza la INFERENCIA completa sobre una imagen estática (JPG/PNG):

  1. Carga el modelo neuronal ya entrenado (emotion_model.pth) y las etiquetas
     desde labels.json.
  2. Abre la imagen de entrada usando OpenCV.
  3. Localiza automáticamente todos los rostros presentes mediante el detector
     Haar Cascade de OpenCV.
  4. Recorta cada rostro, aplica exactamente el mismo preprocesamiento usado
     durante el entrenamiento (escala de grises a 3 canales, redimensionado a
     96x96 y normalización ImageNet).
  5. Pasa el rostro por la red MobileNetV2 y aplica Softmax para obtener la
     emoción ganadora y su porcentaje de confianza.
  6. Dibuja el recuadro con la emoción y el porcentaje de confianza y guarda
     la imagen resultante en disco.

Uso desde la terminal:
    python detect_image.py ruta/a/foto.jpg
    python detect_image.py ruta/a/foto.jpg --output resultado.jpg
================================================================================
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms


# ==============================================================================
# 1. RUTAS Y CONFIGURACIÓN VISUAL
# ==============================================================================

DIRECTORIO_BASE = Path(__file__).resolve().parent
RUTA_MODELO = DIRECTORIO_BASE / "emotion_model.pth"
RUTA_ETIQUETAS = DIRECTORIO_BASE / "labels.json"

# Normalización estándar de ImageNet (debe coincidir exactamente con train.py)
MEDIA_IMAGENET = [0.485, 0.456, 0.406]
DESV_IMAGENET = [0.229, 0.224, 0.225]

# Colores en formato BGR (OpenCV usa Azul-Verde-Rojo) para cada emoción
COLORES_EMOCION = {
    "Feliz": (80, 200, 60),        # Verde
    "Triste": (220, 130, 50),      # Azul
    "Enojado": (55, 65, 230),      # Rojo
    "Sorprendido": (0, 195, 255),  # Amarillo dorado
    "Neutral": (200, 200, 200),    # Gris claro
}


# ==============================================================================
# 2. CARGA DEL MODELO ENTRENADO Y ETIQUETAS
# ==============================================================================

def seleccionar_dispositivo():
    """Selecciona el mejor dispositivo disponible (CUDA, MPS o CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cargar_modelo_y_etiquetas(dispositivo):
    """
    Reconstruye la arquitectura MobileNetV2 sin descargar pesos externos,
    carga nuestros pesos entrenados desde 'emotion_model.pth' y lee 'labels.json'.
    """
    if not RUTA_MODELO.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo entrenado en {RUTA_MODELO}. "
            "Ejecuta primero 'python train.py'."
        )
    if not RUTA_ETIQUETAS.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de etiquetas en {RUTA_ETIQUETAS}."
        )

    # Leemos el diccionario de etiquetas (índice -> nombre en español)
    with open(RUTA_ETIQUETAS, "r", encoding="utf-8") as archivo:
        mapa_etiquetas = json.load(archivo)
    etiquetas = [mapa_etiquetas[str(i)] for i in range(len(mapa_etiquetas))]

    # Cargamos el checkpoint guardado por train.py
    checkpoint = torch.load(RUTA_MODELO, map_location=dispositivo)
    tamano_imagen = checkpoint.get("img_size", 96)

    # Reconstruimos exactamente la misma arquitectura MobileNetV2 de train.py
    modelo = models.mobilenet_v2(weights=None)
    caracteristicas_entrada = modelo.classifier[1].in_features
    modelo.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(caracteristicas_entrada, len(etiquetas)),
    )
    modelo.load_state_dict(checkpoint["model_state_dict"])
    modelo.to(dispositivo)
    modelo.eval()  # Modo evaluación: desactiva Dropout y fija BatchNorm

    return modelo, etiquetas, tamano_imagen


def crear_transformacion_inferencia(tamano_imagen: int):
    """
    Preprocesamiento idéntico al conjunto de validación en train.py:
    escala de grises (3 canales) -> redimensionado -> tensor -> normalización.
    """
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((tamano_imagen, tamano_imagen)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEDIA_IMAGENET, std=DESV_IMAGENET),
    ])


# ==============================================================================
# 3. DETECCIÓN DE ROSTROS Y PREDICCIÓN DE EMOCIONES
# ==============================================================================

def detectar_rostros(imagen_bgr):
    """
    Usa el clasificador Haar Cascade preinstalado en OpenCV para localizar
    rostros frontales dentro de la imagen.
    """
    ruta_cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(ruta_cascade)
    if detector.empty():
        raise RuntimeError("No se pudo cargar el detector Haar Cascade de OpenCV.")

    gris = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2GRAY)
    # Mejora de contraste local para facilitar la detección de rostros
    gris = cv2.equalizeHist(gris)

    # Primer intento: parámetros balanceados para evitar falsos positivos
    rostros = detector.detectMultiScale(
        gris,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )

    # Segundo intento más sensible si no se detectó ningún rostro
    if len(rostros) == 0:
        rostros = detector.detectMultiScale(
            gris,
            scaleFactor=1.08,
            minNeighbors=3,
            minSize=(24, 24),
        )

    return rostros


def predecir_emocion(rostro_bgr, modelo, transformacion, etiquetas, dispositivo):
    """
    Recibe el recorte de un rostro en formato OpenCV (BGR), lo transforma en
    tensor, ejecuta la red neuronal y devuelve:
      - emocion_ganadora (str)
      - confianza_porcentaje (float entre 0 y 100)
      - todas_las_probabilidades (dict emoción -> porcentaje)
    """
    # OpenCV trabaja en BGR; PIL y PyTorch trabajan en RGB
    rostro_rgb = cv2.cvtColor(rostro_bgr, cv2.COLOR_BGR2RGB)
    imagen_pil = Image.fromarray(rostro_rgb)

    # Aplicamos preprocesamiento y añadimos dimensión de lote: [1, 3, H, W]
    tensor = transformacion(imagen_pil).unsqueeze(0).to(dispositivo)

    with torch.no_grad():
        logits = modelo(tensor)
        # Softmax convierte las salidas crudas (logits) en probabilidades que suman 1
        probabilidades = torch.softmax(logits, dim=1)[0].cpu().numpy()

    indice_max = int(probabilidades.argmax())
    emocion_ganadora = etiquetas[indice_max]
    confianza = float(probabilidades[indice_max] * 100.0)

    desglose = {
        etiquetas[i]: round(float(probabilidades[i] * 100.0), 2)
        for i in range(len(etiquetas))
    }
    return emocion_ganadora, confianza, desglose


def dibujar_resultado(imagen_bgr, caja, emocion, confianza):
    """Dibuja el recuadro del rostro y una etiqueta legible con emoción y confianza."""
    x, y, w, h = caja
    color = COLORES_EMOCION.get(emocion, (255, 255, 255))

    # Grosor proporcional al tamaño de la imagen para que siempre se vea nítido
    alto_img = imagen_bgr.shape[0]
    grosor = max(2, int(alto_img / 300))
    escala_fuente = max(0.55, min(1.1, w / 220.0))

    # 1. Recuadro alrededor del rostro
    cv2.rectangle(imagen_bgr, (x, y), (x + w, y + h), color, grosor)

    # 2. Fondo sólido detrás del texto para garantizar legibilidad
    texto = f"{emocion}: {confianza:.1f}%"
    (ancho_txt, alto_txt), linea_base = cv2.getTextSize(
        texto, cv2.FONT_HERSHEY_SIMPLEX, escala_fuente, 2
    )
    y_etiqueta = y - 10 if y - alto_txt - 14 > 0 else y + h + alto_txt + 10
    cv2.rectangle(
        imagen_bgr,
        (x, y_etiqueta - alto_txt - 8),
        (x + ancho_txt + 12, y_etiqueta + linea_base),
        color,
        cv2.FILLED,
    )

    # 3. Texto en blanco o negro con alto contraste
    cv2.putText(
        imagen_bgr,
        texto,
        (x + 6, y_etiqueta - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        escala_fuente,
        (15, 15, 15),
        2,
        cv2.LINE_AA,
    )


# ==============================================================================
# 4. PUNTO DE ENTRADA DEL SCRIPT
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Detecta rostros y predice emociones faciales en una imagen estática."
    )
    parser.add_argument(
        "imagen",
        type=str,
        help="Ruta de la imagen de entrada (JPG, PNG, etc.).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Ruta opcional para guardar la imagen con las predicciones dibujadas.",
    )
    args = parser.parse_args()

    ruta_entrada = Path(args.imagen)
    if not ruta_entrada.exists():
        print(f"[ERROR] No existe la imagen: {ruta_entrada}")
        sys.exit(1)

    imagen_bgr = cv2.imread(str(ruta_entrada))
    if imagen_bgr is None:
        print(f"[ERROR] OpenCV no pudo leer la imagen: {ruta_entrada}")
        sys.exit(1)

    # 1. Cargar IA entrenada y transformaciones
    dispositivo = seleccionar_dispositivo()
    modelo, etiquetas, tamano_imagen = cargar_modelo_y_etiquetas(dispositivo)
    transformacion = crear_transformacion_inferencia(tamano_imagen)

    # 2. Detectar rostros en la imagen
    rostros = detectar_rostros(imagen_bgr)
    imagen_salida = imagen_bgr.copy()
    alto_img, ancho_img = imagen_bgr.shape[:2]

    if len(rostros) == 0:
        # Respaldo útil si la imagen ya es un recorte directo de un rostro
        print("[AVISO] Haar Cascade no detectó un rostro con margen; evaluando la imagen completa...")
        emocion, confianza, desglose = predecir_emocion(
            imagen_bgr, modelo, transformacion, etiquetas, dispositivo
        )
        dibujar_resultado(imagen_salida, (2, 2, ancho_img - 4, alto_img - 4), emocion, confianza)
        print(f"  -> Emoción predicha: {emocion} ({confianza:.2f}%)")
        print(f"  -> Probabilidades:   {desglose}")
    else:
        print(f"[INFO] Se detectaron {len(rostros)} rostro(s) en '{ruta_entrada.name}':")
        for idx, (x, y, w, h) in enumerate(rostros, start=1):
            # Aplicamos un ligero margen (5%) para encuadrar mejor el rostro
            margen = int(0.05 * w)
            x1 = max(0, x - margen)
            y1 = max(0, y - margen)
            x2 = min(ancho_img, x + w + margen)
            y2 = min(alto_img, y + h + margen)

            recorte_rostro = imagen_bgr[y1:y2, x1:x2]
            emocion, confianza, desglose = predecir_emocion(
                recorte_rostro, modelo, transformacion, etiquetas, dispositivo
            )
            dibujar_resultado(imagen_salida, (x, y, w, h), emocion, confianza)

            print(f"  Rostro #{idx} [x={x}, y={y}, w={w}, h={h}]:")
            print(f"    -> Emoción predicha: {emocion} ({confianza:.2f}%)")
            print(f"    -> Probabilidades:   {desglose}")

    # 3. Guardar imagen anotada
    if args.output:
        ruta_salida = Path(args.output)
    else:
        ruta_salida = ruta_entrada.with_name(f"{ruta_entrada.stem}_resultado{ruta_entrada.suffix}")

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ruta_salida), imagen_salida)
    print(f"[OK] Imagen resultante guardada en: {ruta_salida.resolve()}")


if __name__ == "__main__":
    main()
