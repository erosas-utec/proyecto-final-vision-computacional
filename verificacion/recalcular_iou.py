"""Verifica por nombre las métricas de segmentación de las fotos de prueba."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


CARPETA = Path(__file__).resolve().parent
PROYECTO = CARPETA.parent
DATOS = PROYECTO.parent / "datos"
IMAGENES = DATOS / "yolo_vehide" / "images" / "test"
RESULTADOS = PROYECTO / "resultados"
METRICAS = ("iou_yolo", "dice_yolo", "iou_trivial")
UMBRAL = 0.001
TOL_PRUEBA = 1e-12
# tolerancia por el redondeo a seis decimales
TOL_BASELINE = 0.5e-6 + np.finfo(float).eps


def cargar_fotos():
    particion = pd.read_csv(PROYECTO / "particion.csv")
    fotos = particion.loc[particion["conjunto"] == "test"].copy()
    if fotos.empty or fotos["nombre"].duplicated().any():
        raise ValueError("La partición test está vacía o contiene nombres repetidos.")
    anotaciones = {}
    for origen, grupo in fotos.groupby("origen"):
        ruta = DATOS / {"train": "0Train_via_annos.json", "val": "0Val_via_annos.json"}[origen]
        with ruta.open(encoding="utf-8-sig") as archivo:
            originales = json.load(archivo)
        for nombre in grupo["nombre"]:
            anotaciones[nombre] = originales[nombre]["regions"]
        del originales
    return fotos, anotaciones


def leer_imagen(ruta, modo):
    contenido = np.fromfile(ruta, dtype=np.uint8)
    imagen = cv2.imdecode(contenido, modo) if contenido.size else None
    if imagen is None:
        raise ValueError(f"No se pudo decodificar {ruta}")
    return imagen


def hacer_referencia(foto, regiones):
    original = np.zeros((foto.alto, foto.ancho), dtype=np.uint8)
    for region in regiones:
        xy = np.column_stack((region["all_x"], region["all_y"]))
        vertices = np.rint(xy).astype(np.int32)
        # pinta cada polígono
        cv2.fillPoly(original, [vertices], 255)
    ruta = IMAGENES / (Path(foto.nombre).stem + ".jpg")
    alto, ancho = leer_imagen(ruta, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION).shape
    return cv2.resize(original, (ancho, alto), interpolation=cv2.INTER_NEAREST)


def leer_tabla(ruta, nombres, columnas):
    tabla = pd.read_csv(ruta, usecols=["nombre", *columnas], index_col="nombre",
                        float_precision="round_trip")
    faltan = nombres.difference(tabla.index)
    sobran = tabla.index.difference(nombres)
    if tabla.index.has_duplicates or len(faltan) or len(sobran):
        raise ValueError(f"{ruta.name}: {len(faltan)} nombres ausentes, {len(sobran)} "
                         f"adicionales y {tabla.index.duplicated().sum()} repetidos.")
    tabla = tabla.loc[nombres, list(columnas)].apply(pd.to_numeric, errors="raise")
    if not tabla.ge(0).all().all() or not tabla.le(1).all().all():
        raise ValueError(f"{ruta.name} contiene métricas vacías o fuera del intervalo [0, 1].")
    return tabla


def medir_modelo(referencia, ruta):
    modo = cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH | cv2.IMREAD_IGNORE_ORIENTATION
    prediccion = leer_imagen(ruta, modo)
    if prediccion.shape != referencia.shape:
        raise ValueError(f"{ruta.name}: forma {prediccion.shape}, se esperaba {referencia.shape}.")
    if np.any((prediccion != 0) & (prediccion != 255)):
        raise ValueError(f"{ruta.name} contiene valores distintos de 0 y 255.")
    area_total = np.count_nonzero(referencia) + np.count_nonzero(prediccion)
    interseccion = np.count_nonzero((referencia != 0) & (prediccion != 0))
    union = area_total - interseccion
    iou = interseccion / union if union else 1.0
    dice = 2 * interseccion / area_total if area_total else 1.0
    return iou, dice


def crear_prueba(muestra, anotaciones, destino):
    mascaras = destino / "mascaras_prueba"
    mascaras.mkdir(parents=True, exist_ok=True)
    filas = []
    for i, foto in enumerate(muestra.itertuples(index=False)):
        referencia = hacer_referencia(foto, anotaciones[foto.nombre])
        area = np.count_nonzero(referencia)
        if i % 3 == 0:
            caso = "idéntica"
            mascara = referencia
            iou = dice = 1.0
        elif i % 3 == 1:
            caso = "erosionada"
            mascara = cv2.erode(referencia, np.ones((3, 3), np.uint8),
                                borderType=cv2.BORDER_CONSTANT, borderValue=0)
            # métricas esperadas de la máscara erosionada
            restante = np.count_nonzero(mascara)
            iou = restante / area if area else 1.0
            dice = 2 * restante / (area + restante) if area else 1.0
        else:
            caso = "vacía"
            mascara = np.zeros_like(referencia)
            iou = dice = 0.0 if area else 1.0
        ok, contenido = cv2.imencode(".png", mascara)
        if not ok:
            raise ValueError(f"No se pudo codificar la máscara de {foto.nombre}.")
        contenido.tofile(mascaras / (Path(foto.nombre).stem + ".png"))
        filas.append((foto.nombre, iou, dice, area / referencia.size, caso))
    tabla = pd.DataFrame(filas, columns=["nombre", *METRICAS, "caso"])
    # guarda las filas al revés, para probar que se compara por nombre y no por posición
    tabla.iloc[::-1].to_csv(destino / "resultados_prueba.csv", index=False)


def generar_reporte(prueba, propias, publicadas, diferencias, error_baseline):
    etiqueta = "esperado" if prueba else "del proyecto"
    dif_iou = diferencias["iou_yolo"]
    lineas = [
        "# Verificación independiente de la segmentación",
        "",
        ("Prueba con máscaras sintéticas. Se usaron 10 idénticas a la referencia, "
         "10 erosionadas y 10 vacías." if prueba else
         "Evaluación de las máscaras predichas del modelo."),
        "",
        f"Se compararon **{len(propias)} fotos** por nombre.",
        f"**IoU medio propio** {propias['iou_yolo'].mean():.12f}. "
        f"**IoU medio {etiqueta}** {publicadas['iou_yolo'].mean():.12f}.",
        "Cada foto tiene el mismo peso en la media.",
        "",
        "| Métrica | Diferencia absoluta máxima por foto | Fotos con diferencia > 0.001 |",
        "|---|---:|---:|",
    ]
    for metrica in METRICAS:
        delta = diferencias[metrica]
        lineas.append(f"| {metrica} | {delta.max():.12g} | {(delta > UMBRAL).sum()} |")
    if prueba:
        coincide = diferencias.max().max() <= TOL_PRUEBA
        veredicto = ("Las tres métricas coinciden con los valores esperados en cada foto."
                     if coincide else "Alguna métrica difiere de su valor esperado.")
        lineas.extend(["", f"{veredicto} La tolerancia de la prueba es {TOL_PRUEBA:g}."])

    lineas.extend(["", "## Fotos con mayor diferencia absoluta de IoU del modelo", ""])
    mayores = dif_iou[dif_iou > 0].nlargest(10)
    if mayores.empty:
        lineas.append("El IoU coincidió en todas las fotos.")
    else:
        lineas.extend([f"| Foto | IoU propio | IoU {etiqueta} | Diferencia absoluta |",
                       "|---|---:|---:|---:|"])
        for nombre, error in mayores.items():
            lineas.append(f"| {nombre} | {propias.at[nombre, 'iou_yolo']:.12f} | "
                          f"{publicadas.at[nombre, 'iou_yolo']:.12f} | {error:.12g} |")

    peor = error_baseline.idxmax()
    fuera = int((error_baseline > TOL_BASELINE).sum())
    lineas.extend(["", "## Línea base trivial de toda la partición de prueba", "",
                   f"Se cotejaron **{len(error_baseline)} fotos** con "
                   "`baseline_prueba.csv` usando la fracción de píxeles dañados.",
                   f"Diferencia absoluta máxima **{error_baseline.max():.12f}** "
                   f"(`{peor}`).",
                   f"**{fuera} fotos** exceden el margen de redondeo a seis decimales "
                   "(0.0000005, con tolerancia de punto flotante)."])
    return "\n".join(lineas) + "\n"


def verificar(prueba):
    fotos, anotaciones = cargar_fotos()
    nombres = pd.Index(fotos["nombre"])
    baseline = leer_tabla(RESULTADOS / "baseline_prueba.csv", nombres, ["iou_trivial"])
    destino = RESULTADOS
    if prueba:
        muestra = fotos.sample(n=30, random_state=42)
        destino = CARPETA / "_prueba"
        crear_prueba(muestra, anotaciones, destino)
        nombres = pd.Index(muestra["nombre"])
    publicadas = leer_tabla(destino / "resultados_prueba.csv", nombres, METRICAS)

    mediciones = {}
    triviales = {}
    for foto in fotos.itertuples(index=False):
        nombre = foto.nombre
        referencia = hacer_referencia(foto, anotaciones[nombre])
        trivial = np.count_nonzero(referencia) / referencia.size
        triviales[nombre] = trivial
        if nombre in publicadas.index:
            ruta = destino / "mascaras_prueba" / (Path(nombre).stem + ".png")
            iou, dice = medir_modelo(referencia, ruta)
            mediciones[nombre] = (iou, dice, trivial)
    propias = pd.DataFrame.from_dict(mediciones, orient="index", columns=METRICAS)
    diferencias = (propias - publicadas).abs()
    error_baseline = (pd.Series(triviales) - baseline["iou_trivial"]).abs()
    reporte = generar_reporte(prueba, propias, publicadas, diferencias, error_baseline)
    (CARPETA / "reporte_verificacion.md").write_text(reporte, encoding="utf-8")
    print(reporte)
    tolerancia = TOL_PRUEBA if prueba else UMBRAL
    return int(diferencias.max().max() > tolerancia or error_baseline.max() > TOL_BASELINE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prueba", action="store_true",
                        help="genera y verifica 30 máscaras sintéticas en _prueba")
    try:
        sys.exit(verificar(parser.parse_args().prueba))
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        sys.exit(f"Error de verificación: {exc}")
