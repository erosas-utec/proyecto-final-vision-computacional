# -*- coding: utf-8 -*-
"""
Prepara la app de docs/: pasa el modelo a ONNX para que corra en el navegador y arma las fotos de ejemplo.
Solo hace falta si cambia modelo/best.pt. Necesita dos paquetes más: pip install onnx onnxslim

    python _preparar_app.py            modelo y fotos
    python _preparar_app.py --fotos    solo fotos
"""
import io
import json
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd

import utilidades as U
import evaluacion as E

BASE = E.BASE
DOCS = os.path.join(BASE, "docs")
EJEMPLOS = ["15062020_154838image969056.jpg", "16012020_093626image510557.jpg", "30112020_162134image540731.jpg",
            "15012020_092609image690105.jpg", "31012020_085631image382246.jpg", "15012020_084214image677649.jpg"]
DATOS_PERITO = (0.0, 0.0, 0.28, 0.09)      # texto sobreimpreso en estas seis fotos: perito, placa y fecha
LETREROS = {"16012020_093626image510557.jpg": (0.30, 0.0, 0.84, 0.21)}   # dirección reflejada en el vidrio


def exportar_modelo():
    """Convierte best.pt a ONNX y guarda los pesos en 16 bits, con lo que el archivo baja a la mitad."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory() as carpeta:
        pesos = os.path.join(carpeta, "best.pt")
        shutil.copyfile(os.path.join(BASE, "modelo", "best.pt"), pesos)
        modelo = onnx.load(YOLO(pesos).export(format="onnx", imgsz=640, dynamic=True, simplify=True, opset=17))
    del modelo.metadata_props[:]
    conversiones = []
    for tensor in list(modelo.graph.initializer):
        valores = numpy_helper.to_array(tensor)
        if tensor.data_type != TensorProto.FLOAT or valores.size < 64:
            continue
        modelo.graph.initializer.remove(tensor)
        modelo.graph.initializer.append(numpy_helper.from_array(valores.astype(np.float16), tensor.name + "_16"))
        conversiones.append(helper.make_node("Cast", [tensor.name + "_16"], [tensor.name], to=TensorProto.FLOAT))
    nodos = conversiones + list(modelo.graph.node)
    del modelo.graph.node[:]
    modelo.graph.node.extend(nodos)
    onnx.checker.check_model(modelo)
    destino = os.path.join(DOCS, "modelo.onnx")
    onnx.save(modelo, destino)
    print("modelo.onnx: %.1f MB" % (os.path.getsize(destino) / 1e6))


def tapar(imagen, zona, bloque=12, borde=6):
    """Promedia la zona en cuadros de `bloque` píxeles, los une sin escalones y difumina el contorno."""
    alto, ancho = imagen.shape[:2]
    x0, y0, x1, y1 = [int(v * m) for v, m in zip(zona, (ancho, alto, ancho, alto))]
    chica = cv2.resize(imagen[y0:y1, x0:x1], (max(1, (x1 - x0) // bloque), max(1, (y1 - y0) // bloque)), interpolation=cv2.INTER_AREA)
    parche = cv2.resize(chica, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
    capa = cv2.copyMakeBorder(parche, y0, alto - y1, x0, ancho - x1, cv2.BORDER_REPLICATE)
    afuera = np.ones((alto, ancho), np.uint8)
    afuera[y0:y1, x0:x1] = 0
    peso = np.clip(1 - cv2.distanceTransform(afuera, cv2.DIST_L2, 5) / borde, 0, 1)[..., None]
    return np.clip(peso * capa + (1 - peso) * imagen, 0, 255).astype(np.uint8)


def preparar_fotos():
    """Copia seis fotos de prueba, sin datos personales, y su anotación en coordenadas de 0 a 1."""
    entrenamiento, validacion = U.cargar_anotaciones(E.DIR_DATOS)
    anotaciones = {**entrenamiento, **validacion}
    particion = pd.read_csv(os.path.join(BASE, "particion.csv")).set_index("nombre", drop=False)
    calidad = [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    lista = []
    for k, nombre in enumerate(EJEMPLOS, 1):
        fila = particion.loc[nombre]
        imagen = tapar(U.leer_imagen(E.ruta_reducida(fila)), DATOS_PERITO)
        if nombre in U.PLACAS:
            imagen = tapar(imagen, U.PLACAS[nombre], 24)
        if nombre in LETREROS:
            imagen = tapar(imagen, LETREROS[nombre])
        archivo = "foto%d.jpg" % k
        cv2.imencode(".jpg", imagen, calidad)[1].tofile(os.path.join(DOCS, "ejemplos", archivo))
        lista.append({"archivo": archivo, "regiones": [
            {"tipo": U.CLASES_ES[r["class"]],
             "puntos": [[round(x / fila.ancho, 5), round(y / fila.alto, 5)] for x, y in zip(r["all_x"], r["all_y"])]}
            for r in anotaciones[nombre]["regions"]]})
    with io.open(os.path.join(DOCS, "ejemplos", "ejemplos.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(lista, f, ensure_ascii=False, separators=(",", ":"))
    print("ejemplos:", len(lista), "fotos")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--fotos" not in sys.argv:
        exportar_modelo()
    preparar_fotos()
