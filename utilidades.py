# -*- coding: utf-8 -*-
"""
Funciones compartidas: lectura de VehiDE, partición por sesión, métodos clásicos, métricas y pixelado de datos personales.
La primera parte es la misma del perfil, para que la partición y el baseline sean idénticos.
"""
import os
import io
import re
import json
import random
import datetime
import collections

import numpy as np
import cv2

SEMILLA = 2026

# nombre en español de las siete clases del dataset
CLASES_ES = {
    "tray_son": "rayadura",
    "mop_lom": "abolladura",
    "rach": "desgarro",
    "mat_bo_phan": "pieza faltante",
    "be_den": "faro roto",
    "thung": "perforación",
    "vo_kinh": "vidrio roto",
}


# ======================================================================
# Copiado sin cambios del perfil
# ======================================================================

def leer_imagen(ruta):
    """Lee una imagen en BGR, aunque la ruta tenga tildes."""
    datos = np.fromfile(ruta, dtype=np.uint8)
    if datos.size == 0:
        return None
    return cv2.imdecode(datos, cv2.IMREAD_COLOR)


def guardar_imagen(ruta, bgr, calidad=92):
    """Guarda una imagen BGR admitiendo rutas con tildes."""
    ok, buffer = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), calidad])
    if ok:
        buffer.tofile(ruta)
    return ok


def ruta_imagen(nombre, carpeta):
    """Arma la ruta completa de una imagen."""
    return os.path.join(carpeta, nombre)


def poligonos_a_mascara(regiones, alto, ancho):
    """Rasteriza la lista de polígonos de una imagen en una máscara binaria."""
    mascara = np.zeros((alto, ancho), dtype=np.uint8)
    for region in regiones:
        xs = np.array(region["all_x"], dtype=np.int32)
        ys = np.array(region["all_y"], dtype=np.int32)
        # recorta las coordenadas al tamaño de la imagen
        xs = np.clip(xs, 0, ancho - 1)
        ys = np.clip(ys, 0, alto - 1)
        puntos = np.stack([xs, ys], axis=1).reshape((-1, 1, 2))
        cv2.fillPoly(mascara, [puntos], 255)
    return mascara


def cargar_par(nombre, anotaciones, carpeta):
    """Devuelve la imagen en RGB y su máscara binaria de daño."""
    bgr = leer_imagen(ruta_imagen(nombre, carpeta))
    if bgr is None:
        return None, None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    alto, ancho = rgb.shape[:2]
    mascara = poligonos_a_mascara(anotaciones[nombre]["regions"], alto, ancho)
    return rgb, mascara


PATRON_FECHA = re.compile(r"(\d{2})(\d{2})(\d{4})_(\d{2})(\d{2})(\d{2})")
PATRON_ID = re.compile(r"^(\d{4,6})_\d{1,2}_\d{1,2}_\d{1,2}_")
PATRON_H = re.compile(r"^(H\d+)")
VENTANA_SEGUNDOS = 600


def instante_de(nombre):
    """Devuelve la fecha y hora de captura si el nombre la trae."""
    encontrado = PATRON_FECHA.search(nombre)
    if not encontrado:
        return None
    dia, mes, anio, hora, minuto, segundo = map(int, encontrado.groups())
    try:
        return datetime.datetime(anio, mes, dia, hora, minuto, segundo)
    except ValueError:
        return None


def asignar_sesiones(nombres, ventana):
    """Agrupa las fotos en sesiones. Dos fotos consecutivas con menos de `ventana`
    segundos de diferencia quedan en la misma sesión."""
    con_tiempo = sorted((instante_de(n), n) for n in nombres if instante_de(n))
    sesion = {}
    numero = 0
    anterior = None
    for momento, nombre in con_tiempo:
        if anterior is None or (momento - anterior).total_seconds() > ventana:
            numero += 1
        sesion[nombre] = "sesion:%05d" % numero
        anterior = momento
    for nombre in nombres:
        if nombre in sesion:
            continue
        encontrado = PATRON_ID.match(nombre)
        if encontrado:
            sesion[nombre] = "vehiculo:" + encontrado.group(1)
            continue
        encontrado = PATRON_H.match(nombre)
        if encontrado:
            sesion[nombre] = "lote:" + encontrado.group(1)
            continue
        sesion[nombre] = "unica:" + nombre
    return sesion


def iou(prediccion, verdad):
    """Intersección sobre unión entre dos máscaras binarias. Si las dos están vacías devuelve 1."""
    p = prediccion > 0
    v = verdad > 0
    interseccion = np.logical_and(p, v).sum()
    union = np.logical_or(p, v).sum()
    if union == 0:
        return 1.0
    return interseccion / union


def dice(prediccion, verdad):
    """Coeficiente de Dice entre dos máscaras binarias. Si las dos están vacías devuelve 1."""
    p = prediccion > 0
    v = verdad > 0
    suma = p.sum() + v.sum()
    if suma == 0:
        return 1.0
    return 2.0 * np.logical_and(p, v).sum() / suma


AREA_MINIMA = 0.002   # fracción del área total por debajo de la cual se descarta una región


def limpiar_mascara(binaria):
    """Aplica opening y closing y descarta los componentes conectados pequeños."""
    kernel = np.ones((7, 7), np.uint8)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel)

    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8)
    limpia = np.zeros_like(binaria)
    minimo = AREA_MINIMA * binaria.size
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= minimo:
            limpia[etiquetas == i] = 255
    return limpia


def segmentar_saturacion(rgb):
    """Variante A: umbraliza el canal de saturación de HSV con Otsu."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturacion = hsv[:, :, 1]
    saturacion = cv2.GaussianBlur(saturacion, (5, 5), 0)
    _, binaria = cv2.threshold(saturacion, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return limpiar_mascara(binaria)


def segmentar_gradiente(rgb):
    """Variante B: umbraliza la magnitud del gradiente de Sobel con Otsu."""
    gris = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gris = cv2.GaussianBlur(gris, (5, 5), 0)
    gx = cv2.Sobel(gris, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gris, cv2.CV_32F, 0, 1, ksize=3)
    magnitud = np.sqrt(gx ** 2 + gy ** 2)
    magnitud = cv2.normalize(magnitud, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, binaria = cv2.threshold(magnitud, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((15, 15), np.uint8)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel)
    return limpiar_mascara(binaria)


# ======================================================================
# Nuevo del proyecto final
# ======================================================================

# clases del modelo en orden alfabético, con nombres sin tildes
CLASES_ORIGINALES = sorted(CLASES_ES)
NOMBRES_MODELO = {
    "be_den": "faro_roto", "mat_bo_phan": "pieza_faltante", "mop_lom": "abolladura",
    "rach": "desgarro", "thung": "perforacion", "tray_son": "rayadura", "vo_kinh": "vidrio_roto",
}
NOMBRES_ES = [CLASES_ES[c] for c in CLASES_ORIGINALES]

PATRON_Z = re.compile(r"^(?:Thumbnail)?z(\d{13})_", re.IGNORECASE)
LADO_EVALUACION = 640


def cargar_anotaciones(dir_datos):
    """Lee los dos JSON de VehiDE en el mismo orden que el perfil: primero train y luego val."""
    with io.open(os.path.join(dir_datos, "0Train_via_annos.json"), encoding="utf-8") as f:
        ann_train = json.load(f)
    with io.open(os.path.join(dir_datos, "0Val_via_annos.json"), encoding="utf-8") as f:
        ann_val = json.load(f)
    return ann_train, ann_val


def particion_del_perfil(ann_train, ann_val):
    """Reproduce paso a paso la partición por sesión del perfil (70/15/15 por cuotas)."""
    todos_los_nombres = list(ann_train) + list(ann_val)
    sesion_de_nombre = asignar_sesiones(todos_los_nombres, VENTANA_SEGUNDOS)
    todas = {}
    for nombre, info in ann_train.items():
        todas[nombre] = info
    for nombre, info in ann_val.items():
        todas[nombre] = info
    grupos = collections.defaultdict(list)
    for nombre in todas:
        grupos[sesion_de_nombre[nombre]].append(nombre)
    claves = sorted(grupos.keys())
    rng = random.Random(SEMILLA)
    rng.shuffle(claves)
    cuota = {"train": 0.70 * len(todas), "val": 0.15 * len(todas)}
    split = {"train": [], "val": [], "test": []}
    for clave in claves:
        if len(split["train"]) < cuota["train"]:
            destino = "train"
        elif len(split["val"]) < cuota["val"]:
            destino = "val"
        else:
            destino = "test"
        split[destino].extend(grupos[clave])
    return split, sesion_de_nombre, len(claves)


def instante_z(nombre):
    """Identificador de 13 dígitos de los nombres z<número>, dividido entre 1000."""
    encontrado = PATRON_Z.match(nombre)
    if not encontrado:
        return None
    return int(encontrado.group(1)) / 1000.0


PATRON_AAAAMMDD = re.compile(r"^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})")
PATRON_NUMERO = re.compile(r"^\d+\.\w+$")
HUSO_VIETNAM = 7 * 3600   # las fotos con fecha en el nombre están en hora local de Vietnam (UTC+7)


def clave_verificable(nombre):
    """True si el nombre trae la fecha de la foto o un identificador del vehículo o del lote."""
    return (instante_de(nombre) is not None or PATRON_AAAAMMDD.match(nombre) is not None
            or PATRON_ID.match(nombre) is not None or PATRON_H.match(nombre) is not None)


def instante_local(nombre):
    """Segundos para ordenar las fotos: la fecha local del nombre o, en los nombres z, su identificador."""
    momento = instante_de(nombre)
    if momento is None:
        encontrado = PATRON_AAAAMMDD.match(nombre)
        if encontrado:
            anio, mes, dia, hora, minuto, segundo = map(int, encontrado.groups())
            try:
                momento = datetime.datetime(anio, mes, dia, hora, minuto, segundo)
            except ValueError:
                momento = None
    if momento is not None:
        return (momento - datetime.datetime(1970, 1, 1)).total_seconds()
    marca = instante_z(nombre)
    if marca is not None:
        return marca + HUSO_VIETNAM
    return None


def sesiones_linea_de_tiempo(nombres, ventana=VENTANA_SEGUNDOS):
    """Agrupa en una sola cronología todas las fotos con fecha, sin importar el formato del nombre."""
    con_tiempo = sorted((instante_local(n), n) for n in nombres if instante_local(n) is not None)
    sesion = {}
    numero = 0
    anterior = None
    for momento, nombre in con_tiempo:
        if anterior is None or momento - anterior > ventana:
            numero += 1
        sesion[nombre] = "tiempo:%05d" % numero
        anterior = momento
    return sesion


def recortar_poligono(xs, ys, ancho, alto):
    """Intersección del polígono con el rectángulo de la imagen (algoritmo de Sutherland-Hodgman)."""
    puntos = list(zip(map(float, xs), map(float, ys)))
    bordes = [(0, 0.0, True), (0, float(ancho), False), (1, 0.0, True), (1, float(alto), False)]
    for eje, limite, es_minimo in bordes:
        if not puntos:
            break
        dentro = (lambda p: p[eje] >= limite) if es_minimo else (lambda p: p[eje] <= limite)
        nuevos = []
        for i, actual in enumerate(puntos):
            previo = puntos[i - 1]
            if dentro(actual):
                if not dentro(previo):
                    nuevos.append(_corte(previo, actual, eje, limite))
                nuevos.append(actual)
            elif dentro(previo):
                nuevos.append(_corte(previo, actual, eje, limite))
        puntos = nuevos
    if not puntos:
        return np.zeros(0), np.zeros(0)
    arreglo = np.array(puntos)
    return arreglo[:, 0], arreglo[:, 1]


def _corte(a, b, eje, limite):
    """Punto donde el segmento a-b cruza la recta eje = limite."""
    t = (limite - a[eje]) / (b[eje] - a[eje])
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


def mascara_poligonos(regiones, alto, ancho):
    """Máscara binaria de los polígonos sin mover sus vértices. fillPoly solo pinta lo que cae dentro de la foto."""
    mascara = np.zeros((alto, ancho), dtype=np.uint8)
    for region in regiones:
        xs = np.round(np.array(region["all_x"], dtype=np.float64)).astype(np.int32)
        ys = np.round(np.array(region["all_y"], dtype=np.float64)).astype(np.int32)
        if len(xs) < 3:
            continue
        puntos = np.stack([xs, ys], axis=1).reshape((-1, 1, 2))
        cv2.fillPoly(mascara, [puntos], 255)
    return mascara


def dhash(bgr, tamano=8):
    """Huella perceptual de 64 bits: compara el brillo de píxeles vecinos en una versión de 9 x 8."""
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    chica = cv2.resize(gris, (tamano + 1, tamano), interpolation=cv2.INTER_AREA)
    bits = (chica[:, 1:] > chica[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


FRANJA_PERITO = (0.0, 0.0, 0.45, 0.17)   # (x0, y0, x1, y1) en fracción de la foto
PLACAS = {                               # placas visibles en fotos que se publican
    "31012020_093734image787078.jpg": (0.72, 0.12, 1.0, 0.58),
    "15012020_084214image677649.jpg": (0.945, 0.05, 1.0, 0.30),
    "03012020_144826image786930.jpg": (0.32, 0.62, 0.83, 0.80),
    "07012020_145833image337164.jpg": (0.42, 0.41, 0.55, 0.50),
}


def pixelar(imagen, zona, bloque):
    """Pixela en la misma imagen la zona (x0, y0, x1, y1), dada en fracción del ancho y del alto."""
    alto, ancho = imagen.shape[:2]
    x0, x1 = int(zona[0] * ancho), max(int(zona[0] * ancho) + 1, int(zona[2] * ancho))
    y0, y1 = int(zona[1] * alto), max(int(zona[1] * alto) + 1, int(zona[3] * alto))
    w, h = x1 - x0, y1 - y0
    chica = cv2.resize(imagen[y0:y1, x0:x1], (max(1, w // bloque), max(1, h // bloque)), interpolation=cv2.INTER_AREA)
    imagen[y0:y1, x0:x1] = cv2.resize(chica, (w, h), interpolation=cv2.INTER_NEAREST)


def difuminar_franja(imagen, nombre=None):
    """Copia de la foto con los datos del perito pixelados y, si se conoce, también la placa."""
    salida = imagen.copy()
    pixelar(salida, FRANJA_PERITO, 12)
    if nombre in PLACAS:
        pixelar(salida, PLACAS[nombre], 36)
    return salida


def tamano_evaluacion(alto, ancho, lado=LADO_EVALUACION):
    """Tamaño (alto, ancho) de la imagen reducida a `lado` píxeles de lado mayor, sin agrandar."""
    escala = min(1.0, float(lado) / max(alto, ancho))
    return max(1, int(round(alto * escala))), max(1, int(round(ancho * escala)))


def verdad_a_resolucion(regiones, alto, ancho, lado=LADO_EVALUACION):
    """Máscara de referencia rasterizada en tamaño original y llevada a la resolución de evaluación."""
    mascara = mascara_poligonos(regiones, alto, ancho)
    alto_e, ancho_e = tamano_evaluacion(alto, ancho, lado)
    if (alto_e, ancho_e) == (alto, ancho):
        return mascara
    return cv2.resize(mascara, (ancho_e, alto_e), interpolation=cv2.INTER_NEAREST)
