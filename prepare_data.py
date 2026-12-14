"""
================================================================================
FASE 2: DESCARGA Y PREPARACIÓN DEL DATASET DE EMOCIONES FACIALES (prepare_data.py)
================================================================================
Este script descarga automáticamente el dataset FER2013 desde Hugging Face
(sin necesidad de llaves o tokens de API), selecciona las 5 emociones principales
(Feliz, Triste, Enojado, Sorprendido y Neutral), balancea la cantidad de imágenes
por clase y las organiza en carpetas listas para entrenar nuestra red neuronal:

    data/
      ├── train/
      │     ├── Enojado/
      │     ├── Feliz/
      │     ├── Neutral/
      │     ├── Sorprendido/
      │     └── Triste/
      └── val/
            ├── Enojado/
            ├── Feliz/
            ├── Neutral/
            ├── Sorprendido/
            └── Triste/

¿Por qué balanceamos las clases?
Porque en los datasets reales suele haber muchas más fotos de "Feliz" que de
otras emociones. Si entrenamos con clases desbalanceadas, la Inteligencia
Artificial puede sesgarse y predecir casi siempre la clase mayoritaria.
================================================================================
"""

from collections import defaultdict
from pathlib import Path
import random
import shutil

from datasets import load_dataset
from PIL import Image


# ==============================================================================
# 1. CONFIGURACIÓN GENERAL DEL PREPROCESAMIENTO
# ==============================================================================

# Semilla aleatoria fija para garantizar resultados reproducibles
SEMILLA = 42

# Carpeta raíz donde se guardará el dataset organizado por carpetas
DIRECTORIO_SALIDA = Path(__file__).resolve().parent / "data"

# Cantidad de imágenes por clase (equilibrio entre rapidez y precisión)
# Total: 1,000 imágenes por clase (800 entrenamiento + 200 validación) = 5,000 imágenes
IMAGENES_TRAIN_POR_CLASE = 800
IMAGENES_VAL_POR_CLASE = 200

# Repositorios públicos en Hugging Face (en formato Parquet, sin clave de API)
DATASETS_CANDIDATOS = [
    "AutumnQiu/fer2013",
    "abhilash88/fer2013-enhanced",
]

# Mapeo del nombre en inglés del dataset original hacia nuestras 5 clases en español
MAPEO_INGLES_A_ESPANOL = {
    "happy": "Feliz",
    "happiness": "Feliz",
    "sad": "Triste",
    "sadness": "Triste",
    "angry": "Enojado",
    "anger": "Enojado",
    "surprise": "Sorprendido",
    "surprised": "Sorprendido",
    "neutral": "Neutral",
}

# Mapeo estándar de respaldo para FER2013 (en caso de que el dataset no incluya nombres)
MAPEO_FER2013_ESTANDAR = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral",
}


# ==============================================================================
# 2. FUNCIONES AUXILIARES DE DESCARGA Y EXTRACCIÓN
# ==============================================================================

def descargar_dataset_huggingface():
    """
    Intenta descargar el dataset de emociones faciales desde Hugging Face.
    Si el primer repositorio falla, prueba automáticamente con el de respaldo.
    """
    ultimo_error = None
    for nombre_repo in DATASETS_CANDIDATOS:
        print(f"[INFO] Intentando descargar dataset desde Hugging Face: {nombre_repo} ...")
        try:
            dataset = load_dataset(nombre_repo)
            print(f"[OK] Dataset '{nombre_repo}' descargado correctamente.")
            print(f"[INFO] Divisiones disponibles: {list(dataset.keys())}")
            return dataset, nombre_repo
        except Exception as error:
            print(f"[AVISO] No se pudo descargar '{nombre_repo}': {error}")
            ultimo_error = error
    raise RuntimeError(f"No fue posible descargar ningún dataset. Último error: {ultimo_error}")


def obtener_mapa_etiquetas(split_dataset):
    """
    Lee los metadatos de la columna 'label' del dataset para identificar qué
    número corresponde a cada emoción (evitando errores de orden de clases).
    """
    columna_label = split_dataset.features.get("label")
    if columna_label is not None and hasattr(columna_label, "names") and columna_label.names:
        mapa = {idx: nombre.lower().strip() for idx, nombre in enumerate(columna_label.names)}
        print(f"[INFO] Etiquetas detectadas automáticamente desde el dataset: {mapa}")
        return mapa

    print("[AVISO] El dataset no expone nombres de clases; usando mapeo estándar FER2013.")
    return MAPEO_FER2013_ESTANDAR


def convertir_a_pil(imagen_cruda):
    """
    Asegura que cualquier imagen del dataset se convierta a un objeto PIL
    en formato RGB (3 canales), compatible con MobileNetV2.
    """
    if isinstance(imagen_cruda, Image.Image):
        return imagen_cruda.convert("RGB")
    return Image.fromarray(imagen_cruda).convert("RGB")


def recolectar_ejemplos_por_clase(split_dataset, mapa_etiquetas):
    """
    Recorre una división del dataset (por ejemplo 'train' o 'valid') y agrupa
    los índices de las imágenes según nuestras 5 emociones objetivo en español.
    """
    indices_por_clase = defaultdict(list)

    # Obtenemos toda la columna de etiquetas de golpe (muy rápido en PyArrow)
    etiquetas = split_dataset["label"]
    for idx, etiqueta_id in enumerate(etiquetas):
        # Algunas variantes guardan la etiqueta como texto directo, otras como entero
        if isinstance(etiqueta_id, str):
            nombre_en = etiqueta_id.lower().strip()
        else:
            nombre_en = mapa_etiquetas.get(int(etiqueta_id), "")

        nombre_es = MAPEO_INGLES_A_ESPANOL.get(nombre_en)
        if nombre_es is not None:
            indices_por_clase[nombre_es].append(idx)

    return indices_por_clase


def guardar_subconjunto(split_dataset, indices_por_clase, carpeta_destino, max_por_clase, rng):
    """
    Mezcla aleatoriamente los índices disponibles para cada emoción, toma hasta
    `max_por_clase` imágenes y las guarda como archivos PNG en su carpeta.
    """
    resumen = {}
    for emocion in sorted(indices_por_clase.keys()):
        carpeta_clase = carpeta_destino / emocion
        carpeta_clase.mkdir(parents=True, exist_ok=True)

        indices = list(indices_por_clase[emocion])
        rng.shuffle(indices)
        seleccionados = indices[:max_por_clase]

        for numero, idx in enumerate(seleccionados):
            ejemplo = split_dataset[idx]
            imagen = convertir_a_pil(ejemplo["image"])
            ruta_archivo = carpeta_clase / f"{emocion.lower()}_{numero:04d}.png"
            imagen.save(ruta_archivo, format="PNG")

        resumen[emocion] = len(seleccionados)
        print(f"   -> {emocion:12s}: {len(seleccionados)} imágenes guardadas en {carpeta_clase.name}/")

    return resumen


# ==============================================================================
# 3. FLUJO PRINCIPAL DE PREPARACIÓN DE DATOS
# ==============================================================================

def main():
    rng = random.Random(SEMILLA)

    # Paso 1: Descargar dataset desde Hugging Face
    dataset, nombre_repo = descargar_dataset_huggingface()

    # Paso 2: Limpiar carpeta de salida si ya existía de una ejecución previa
    if DIRECTORIO_SALIDA.exists():
        print(f"[INFO] Limpiando carpeta previa: {DIRECTORIO_SALIDA}")
        shutil.rmtree(DIRECTORIO_SALIDA)

    carpeta_train = DIRECTORIO_SALIDA / "train"
    carpeta_val = DIRECTORIO_SALIDA / "val"
    carpeta_train.mkdir(parents=True, exist_ok=True)
    carpeta_val.mkdir(parents=True, exist_ok=True)

    # Paso 3: Identificar las divisiones disponibles (train / valid / test)
    split_train = dataset["train"]
    mapa_etiquetas = obtener_mapa_etiquetas(split_train)

    # Verificamos si el dataset ya trae un split de validación separado
    nombre_split_val = None
    for candidato in ("valid", "validation", "test"):
        if candidato in dataset:
            nombre_split_val = candidato
            break

    print("\n[INFO] Agrupando imágenes por emoción objetivo...")
    indices_train = recolectar_ejemplos_por_clase(split_train, mapa_etiquetas)

    if nombre_split_val is not None:
        print(f"[INFO] Usando la división oficial '{nombre_split_val}' para validación.")
        split_val = dataset[nombre_split_val]
        indices_val = recolectar_ejemplos_por_clase(split_val, mapa_etiquetas)

        print(f"\n[INFO] Guardando conjunto de ENTRENAMIENTO (hasta {IMAGENES_TRAIN_POR_CLASE} por clase):")
        resumen_train = guardar_subconjunto(
            split_train, indices_train, carpeta_train, IMAGENES_TRAIN_POR_CLASE, rng
        )

        print(f"\n[INFO] Guardando conjunto de VALIDACIÓN (hasta {IMAGENES_VAL_POR_CLASE} por clase):")
        resumen_val = guardar_subconjunto(
            split_val, indices_val, carpeta_val, IMAGENES_VAL_POR_CLASE, rng
        )
    else:
        # Si solo existiera 'train', dividimos manualmente en train y val sin solapamiento
        print("[INFO] Dividiendo 'train' manualmente en entrenamiento y validación...")
        indices_train_final = {}
        indices_val_final = {}
        for emocion, lista_idx in indices_train.items():
            rng.shuffle(lista_idx)
            indices_val_final[emocion] = lista_idx[:IMAGENES_VAL_POR_CLASE]
            indices_train_final[emocion] = lista_idx[
                IMAGENES_VAL_POR_CLASE : IMAGENES_VAL_POR_CLASE + IMAGENES_TRAIN_POR_CLASE
            ]

        print(f"\n[INFO] Guardando conjunto de ENTRENAMIENTO:")
        resumen_train = guardar_subconjunto(
            split_train, indices_train_final, carpeta_train, IMAGENES_TRAIN_POR_CLASE, rng
        )

        print(f"\n[INFO] Guardando conjunto de VALIDACIÓN:")
        resumen_val = guardar_subconjunto(
            split_train, indices_val_final, carpeta_val, IMAGENES_VAL_POR_CLASE, rng
        )

    # Paso 4: Mostrar resumen final del dataset preparado
    total_train = sum(resumen_train.values())
    total_val = sum(resumen_val.values())
    print("\n" + "=" * 65)
    print(f"DATASET LISTO ({nombre_repo})")
    print(f"  Ruta:          {DIRECTORIO_SALIDA}")
    print(f"  Entrenamiento: {total_train} imágenes ({resumen_train})")
    print(f"  Validación:    {total_val} imágenes ({resumen_val})")
    print(f"  Total:         {total_train + total_val} imágenes en {len(resumen_train)} clases")
    print("=" * 65)


if __name__ == "__main__":
    main()
