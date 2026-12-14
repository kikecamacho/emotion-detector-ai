"""
================================================================================
FASE 4 (PARTE B): DETECCIÓN DE EMOCIONES EN TIEMPO REAL CON WEBCAM (detect_webcam.py)
================================================================================
Este script abre la cámara web en tiempo real usando OpenCV (con soporte nativo
para macOS mediante AVFoundation), detecta rostros cuadro por cuadro y muestra
la emoción predicha y el porcentaje de confianza en vivo sobre el video.

Flujo en cada fotograma (frame) del video:
  1. Capturamos un fotograma desde la cámara web y lo volteamos como espejo.
  2. Detectamos los rostros presentes con Haar Cascade en escala de grises.
  3. Recortamos cada rostro, aplicamos el mismo preprocesamiento de train.py
     y ejecutamos la red neuronal MobileNetV2 entrenada.
  4. Dibujamos sobre el video el recuadro del rostro, la emoción ganadora,
     el porcentaje de confianza y una barra visual de confianza.
  5. Al presionar la tecla 'q' (o 'ESC'), liberamos la cámara y cerramos las
     ventanas limpiamente.

Uso desde la terminal:
    python detect_webcam.py
    python detect_webcam.py --camera 0
================================================================================
"""

import argparse
import json
from pathlib import Path
import platform
import sys
import time

import cv2
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms


# ==============================================================================
# 1. CONFIGURACIÓN GENERAL Y COLORES
# ==============================================================================

DIRECTORIO_BASE = Path(__file__).resolve().parent
RUTA_MODELO = DIRECTORIO_BASE / "emotion_model.pth"
RUTA_ETIQUETAS = DIRECTORIO_BASE / "labels.json"

MEDIA_IMAGENET = [0.485, 0.456, 0.406]
DESV_IMAGENET = [0.229, 0.224, 0.225]

COLORES_EMOCION = {
    "Feliz": (80, 200, 60),        # Verde
    "Triste": (220, 130, 50),      # Azul
    "Enojado": (55, 65, 230),      # Rojo
    "Sorprendido": (0, 195, 255),  # Amarillo dorado
    "Neutral": (200, 200, 200),    # Gris claro
}


# ==============================================================================
# 2. CARGA DEL MODELO ENTRENADO Y PREPROCESAMIENTO
# ==============================================================================

def seleccionar_dispositivo():
    """Selecciona automáticamente el mejor hardware disponible (CUDA, MPS o CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cargar_modelo_y_etiquetas(dispositivo):
    """Carga MobileNetV2 entrenado desde emotion_model.pth y el mapeo labels.json."""
    if not RUTA_MODELO.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo entrenado en {RUTA_MODELO}. "
            "Ejecuta primero 'python train.py'."
        )
    if not RUTA_ETIQUETAS.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de etiquetas en {RUTA_ETIQUETAS}."
        )

    with open(RUTA_ETIQUETAS, "r", encoding="utf-8") as archivo:
        mapa_etiquetas = json.load(archivo)
    etiquetas = [mapa_etiquetas[str(i)] for i in range(len(mapa_etiquetas))]

    checkpoint = torch.load(RUTA_MODELO, map_location=dispositivo)
    tamano_imagen = checkpoint.get("img_size", 96)

    modelo = models.mobilenet_v2(weights=None)
    caracteristicas_entrada = modelo.classifier[1].in_features
    modelo.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(caracteristicas_entrada, len(etiquetas)),
    )
    modelo.load_state_dict(checkpoint["model_state_dict"])
    modelo.to(dispositivo)
    modelo.eval()

    return modelo, etiquetas, tamano_imagen


def crear_transformacion_inferencia(tamano_imagen: int):
    """Transformación idéntica a la usada en entrenamiento y validación."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((tamano_imagen, tamano_imagen)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEDIA_IMAGENET, std=DESV_IMAGENET),
    ])


def predecir_emocion(rostro_bgr, modelo, transformacion, etiquetas, dispositivo):
    """Ejecuta la red neuronal sobre un recorte facial y devuelve (emoción, confianza)."""
    rostro_rgb = cv2.cvtColor(rostro_bgr, cv2.COLOR_BGR2RGB)
    imagen_pil = Image.fromarray(rostro_rgb)
    tensor = transformacion(imagen_pil).unsqueeze(0).to(dispositivo)

    with torch.no_grad():
        logits = modelo(tensor)
        probabilidades = torch.softmax(logits, dim=1)[0].cpu().numpy()

    indice_max = int(probabilidades.argmax())
    return etiquetas[indice_max], float(probabilidades[indice_max] * 100.0)


# ==============================================================================
# 3. APERTURA DE CÁMARA (COMPATIBLE CON MACOS) Y VISUALIZACIÓN EN VIVO
# ==============================================================================

def abrir_camara(indice_camara: int):
    """
    Abre la cámara web usando el backend nativo AVFoundation en macOS para
    mayor estabilidad y rapidez al iniciar y cerrar.
    """
    if platform.system() == "Darwin":
        captura = cv2.VideoCapture(indice_camara, cv2.CAP_AVFOUNDATION)
        if captura.isOpened():
            return captura
        captura.release()

    # Respaldo genérico multiplataforma
    return cv2.VideoCapture(indice_camara)


def dibujar_superposicion(frame, caja, emocion, confianza):
    """Dibuja recuadro, etiqueta con porcentaje y barra de confianza sobre el rostro."""
    x, y, w, h = caja
    color = COLORES_EMOCION.get(emocion, (255, 255, 255))

    # 1. Recuadro alrededor del rostro
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # 2. Etiqueta superior con fondo sólido
    texto = f"{emocion}: {confianza:.1f}%"
    (ancho_txt, alto_txt), linea_base = cv2.getTextSize(
        texto, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2
    )
    y_texto = y - 12 if y - alto_txt - 16 > 0 else y + h + alto_txt + 12

    cv2.rectangle(
        frame,
        (x, y_texto - alto_txt - 8),
        (x + ancho_txt + 12, y_texto + linea_base),
        color,
        cv2.FILLED,
    )
    cv2.putText(
        frame,
        texto,
        (x + 6, y_texto - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (15, 15, 15),
        2,
        cv2.LINE_AA,
    )

    # 3. Barra de confianza debajo del rostro
    barra_y = min(frame.shape[0] - 12, y + h + 6)
    ancho_relleno = int(w * (confianza / 100.0))
    cv2.rectangle(frame, (x, barra_y), (x + w, barra_y + 8), (50, 50, 50), cv2.FILLED)
    cv2.rectangle(frame, (x, barra_y), (x + ancho_relleno, barra_y + 8), color, cv2.FILLED)


# ==============================================================================
# 4. BUCLE PRINCIPAL EN TIEMPO REAL
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Detector de emociones faciales en tiempo real con cámara web."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Índice de la cámara web a utilizar (por defecto: 0).",
    )
    args = parser.parse_args()

    # 1. Cargar modelo entrenado y detector de rostros
    dispositivo = seleccionar_dispositivo()
    print(f"[INFO] Cargando modelo entrenado en dispositivo: {dispositivo} ...")
    modelo, etiquetas, tamano_imagen = cargar_modelo_y_etiquetas(dispositivo)
    transformacion = crear_transformacion_inferencia(tamano_imagen)

    ruta_cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector_rostros = cv2.CascadeClassifier(ruta_cascade)
    if detector_rostros.empty():
        print("[ERROR] No se pudo cargar el detector Haar Cascade de OpenCV.")
        sys.exit(1)

    # 2. Iniciar cámara web
    print(f"[INFO] Abriendo cámara web #{args.camera} ...")
    captura = abrir_camara(args.camera)
    if not captura.isOpened():
        print("[ERROR] No se pudo abrir la cámara web.")
        if platform.system() == "Darwin":
            print(
                "        En macOS, verifica los permisos en:\n"
                "        Ajustes del Sistema -> Privacidad y seguridad -> Cámara\n"
                "        y habilita el acceso para tu aplicación de Terminal."
            )
        sys.exit(1)

    # Resolución equilibrada para video fluido y buena detección facial
    captura.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    captura.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    nombre_ventana = "Detector de Emociones IA - Presiona 'q' para salir"
    cv2.namedWindow(nombre_ventana, cv2.WINDOW_NORMAL)
    print("[OK] Cámara iniciada. Presiona la tecla 'q' o 'ESC' en la ventana para salir.")

    tiempo_previo = time.time()

    try:
        while True:
            exito, frame = captura.read()
            if not exito:
                print("[AVISO] No se pudo leer un fotograma de la cámara. Cerrando...")
                break

            # Efecto espejo para una experiencia más natural frente a la cámara
            frame = cv2.flip(frame, 1)
            alto_img, ancho_img = frame.shape[:2]

            # Conversión a escala de grises para el detector de rostros Haar Cascade
            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gris = cv2.equalizeHist(gris)

            rostros = detector_rostros.detectMultiScale(
                gris,
                scaleFactor=1.15,
                minNeighbors=5,
                minSize=(60, 60),
            )

            # Clasificar cada rostro detectado en este fotograma
            for (x, y, w, h) in rostros:
                margen = int(0.05 * w)
                x1 = max(0, x - margen)
                y1 = max(0, y - margen)
                x2 = min(ancho_img, x + w + margen)
                y2 = min(alto_img, y + h + margen)

                recorte_rostro = frame[y1:y2, x1:x2]
                if recorte_rostro.size == 0:
                    continue

                emocion, confianza = predecir_emocion(
                    recorte_rostro, modelo, transformacion, etiquetas, dispositivo
                )
                dibujar_superposicion(frame, (x, y, w, h), emocion, confianza)

            # Calcular y mostrar FPS + barra de instrucciones
            ahora = time.time()
            fps = 1.0 / max(1e-6, ahora - tiempo_previo)
            tiempo_previo = ahora

            cv2.rectangle(frame, (0, 0), (ancho_img, 34), (20, 20, 20), cv2.FILLED)
            cv2.putText(
                frame,
                f"FPS: {fps:4.1f}  |  Rostros: {len(rostros)}  |  Presiona 'q' para salir",
                (12, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(nombre_ventana, frame)

            # Manejo limpio de cierre: tecla 'q', 'Q', 'ESC' (27) o botón X de la ventana
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(nombre_ventana, cv2.WND_PROP_VISIBLE) < 1:
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupción recibida desde la terminal.")
    finally:
        # Liberación limpia de recursos (muy importante en macOS para no dejar la cámara bloqueada)
        captura.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        print("[OK] Cámara liberada y ventana cerrada correctamente.")


if __name__ == "__main__":
    main()
