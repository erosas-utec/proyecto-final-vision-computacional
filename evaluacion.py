# -*- coding: utf-8 -*-
"""
Funciones de evaluación del proyecto final. Todas las métricas se calculan a la misma
resolución: la foto reducida a 640 píxeles de lado mayor (utilidades.LADO_EVALUACION).
"""
import csv
import io
import os
import time

import numpy as np
import cv2

import utilidades as U

BASE = os.path.dirname(os.path.abspath(__file__))
DIR_DATOS = os.path.join(os.path.dirname(BASE), "datos")
DIR_YOLO = os.path.join(DIR_DATOS, "yolo_vehide")
CARPETAS_ORIGEN = {"train": os.path.join(DIR_DATOS, "image", "image"),
                   "val": os.path.join(DIR_DATOS, "validation", "validation")}
IOU_EMPAREJAR = 0.5


def leer_particion():
    """Filas de particion.csv como diccionarios."""
    with io.open(os.path.join(BASE, "particion.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ruta_reducida(fila):
    """Ruta de la foto reducida a 640 que usa el modelo."""
    stem = os.path.splitext(fila["nombre"])[0]
    return os.path.join(DIR_YOLO, "images", fila["conjunto"], stem + ".jpg")


def ruta_original(fila):
    """Ruta de la foto original de VehiDE."""
    return os.path.join(CARPETAS_ORIGEN[fila["origen"]], fila["nombre"])


def verdad_union(fila, anotaciones):
    """Máscara de referencia (unión de todos los daños) a la resolución de evaluación."""
    return U.verdad_a_resolucion(anotaciones[fila["nombre"]]["regions"], int(fila["alto"]), int(fila["ancho"]))


def verdad_instancias(fila, anotaciones):
    """Lista de (clase, máscara) de cada daño anotado, a la resolución de evaluación."""
    alto, ancho = int(fila["alto"]), int(fila["ancho"])
    salida = []
    for region in anotaciones[fila["nombre"]]["regions"]:
        mascara = U.verdad_a_resolucion([region], alto, ancho)
        if mascara.any():
            salida.append((U.CLASES_ORIGINALES.index(region["class"]), mascara > 0))
    return salida


def predecir(modelo, ruta, conf=0.05, device=None):
    """Corre YOLO sobre una foto reducida y devuelve máscaras, clases, confianzas y milisegundos."""
    inicio = time.perf_counter()
    resultado = modelo.predict(ruta, imgsz=U.LADO_EVALUACION, conf=conf, iou=0.7, retina_masks=True,
                               verbose=False, device=device)[0]
    ms = 1000 * (time.perf_counter() - inicio)
    alto, ancho = resultado.orig_shape
    if resultado.masks is None or len(resultado.boxes) == 0:
        return np.zeros((0, alto, ancho), bool), np.zeros(0, int), np.zeros(0, float), ms
    mascaras = resultado.masks.data.cpu().numpy() > 0.5
    clases = resultado.boxes.cls.cpu().numpy().astype(int)
    confianzas = resultado.boxes.conf.cpu().numpy().astype(float)
    if mascaras.shape[1:] != (alto, ancho):
        raise ValueError("La máscara no tiene el tamaño de la foto: %s frente a %s" % (mascaras.shape[1:], (alto, ancho)))
    return mascaras, clases, confianzas, ms


def union_desde(mascaras, confianzas, tau):
    """Unión de las instancias con confianza mayor o igual a tau."""
    elegidas = confianzas >= tau
    if mascaras.shape[0] == 0 or not elegidas.any():
        return np.zeros(mascaras.shape[1:], np.uint8)
    return (mascaras[elegidas].any(axis=0) * 255).astype(np.uint8)


def iou_mascaras(a, b):
    """IoU entre dos máscaras booleanas, para emparejar daños. Si las dos están vacías devuelve 0."""
    union = np.logical_or(a, b).sum()
    return 0.0 if union == 0 else np.logical_and(a, b).sum() / union


def emparejar(mascaras, clases, confianzas, verdades, tau, misma_clase=True):
    """TP, FP y FN por daño, como en la sesión 11 pero con el IoU entre máscaras en vez de cajas:
    predicciones de mayor a menor confianza, cada referencia se usa una sola vez y acierta con IoU >= 0.5."""
    orden = [i for i in np.argsort(-confianzas) if confianzas[i] >= tau]
    libre = [True] * len(verdades)
    tp = fp = 0
    for i in orden:
        mejor, mejor_iou = -1, 0.0
        for j, (clase_ref, mascara_ref) in enumerate(verdades):
            if not libre[j] or (misma_clase and clase_ref != clases[i]):
                continue
            valor = iou_mascaras(mascaras[i], mascara_ref)
            if valor >= IOU_EMPAREJAR and valor > mejor_iou:
                mejor, mejor_iou = j, valor
        if mejor >= 0:
            libre[mejor] = False
            tp += 1
        else:
            fp += 1
    return tp, fp, sum(libre)


def emparejar_detalle(mascaras, clases, confianzas, verdades, tau):
    """Igual que emparejar, pero devuelve qué predicciones fueron TP y qué referencias quedaron sin pareja."""
    orden = [i for i in np.argsort(-confianzas) if confianzas[i] >= tau]
    libre = [True] * len(verdades)
    es_tp = {}
    for i in orden:
        mejor, mejor_iou = -1, 0.0
        for j, (clase_ref, mascara_ref) in enumerate(verdades):
            if not libre[j] or clase_ref != clases[i]:
                continue
            valor = iou_mascaras(mascaras[i], mascara_ref)
            if valor >= IOU_EMPAREJAR and valor > mejor_iou:
                mejor, mejor_iou = j, valor
        es_tp[i] = mejor >= 0
        if mejor >= 0:
            libre[mejor] = False
    sin_pareja = [j for j, l in enumerate(libre) if l]
    return orden, es_tp, sin_pareja


def matriz_confusion(mascaras, clases, confianzas, verdades, tau, n=7):
    """Matriz de confusión por daño. Filas: tipo anotado. Columnas: tipo predicho. La última fila cuenta
    los FP ("sin daño anotado") y la última columna los FN ("no detectado"). Primero se empareja con el
    mismo tipo y luego, con lo que sobra, sin exigirlo."""
    matriz = np.zeros((n + 1, n + 1), int)
    predichas = [i for i in np.argsort(-confianzas) if confianzas[i] >= tau]
    libres = list(range(len(verdades)))
    for mismo_tipo in (True, False):
        for i in list(predichas):
            valores = [(iou_mascaras(mascaras[i], verdades[j][1]), j) for j in libres
                       if not mismo_tipo or verdades[j][0] == clases[i]]
            valores = [(v, j) for v, j in valores if v >= IOU_EMPAREJAR]
            if valores:
                j = max(valores, key=lambda vj: (vj[0], -vj[1]))[1]
                matriz[verdades[j][0], clases[i]] += 1
                libres.remove(j)
                predichas.remove(i)
    for j in libres:
        matriz[verdades[j][0], n] += 1
    for i in predichas:
        matriz[n, clases[i]] += 1
    return matriz


def contornos(rgb, mascara, color, grosor=2):
    """Dibuja el contorno de una máscara sobre una copia de la imagen."""
    salida = rgb.copy()
    bordes, _ = cv2.findContours((mascara > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(salida, bordes, -1, color, grosor)
    return salida


def pintar(rgb, mascara, color, alfa=0.45):
    """Pinta una máscara semitransparente sobre una copia de la imagen."""
    salida = rgb.copy()
    zona = mascara > 0
    salida[zona] = ((1 - alfa) * salida[zona] + alfa * np.array(color)).astype(np.uint8)
    return salida


def resumen_conteos(tp, fp, fn):
    """Precision, recall y F1. Si el denominador es 0, devuelve 0."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return precision, recall, f1


def baseline_clasico(ruta_orig, tam_eval):
    """Los dos métodos clásicos del perfil (a 512 de lado mayor) llevados a la resolución de evaluación."""
    bgr = U.leer_imagen(ruta_orig)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    escala = 512.0 / max(rgb.shape[:2])
    if escala < 1:
        rgb = cv2.resize(rgb, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    alto_e, ancho_e = tam_eval
    salida = {}
    for nombre, funcion in (("saturacion", U.segmentar_saturacion), ("gradiente", U.segmentar_gradiente)):
        prediccion = funcion(rgb)
        salida[nombre] = cv2.resize(prediccion, (ancho_e, alto_e), interpolation=cv2.INTER_NEAREST)
    return salida


def tramo_area(fraccion):
    """Tramo de tamaño del daño según la fracción de la foto que ocupa."""
    if fraccion < 0.01:
        return "menos de 1 %"
    if fraccion < 0.05:
        return "1 a 5 %"
    if fraccion < 0.30:
        return "5 a 30 %"
    return "más de 30 %"
