# -*- coding: utf-8 -*-
"""
Comprueba que la app da el mismo resultado que el cuaderno: corre docs/modelo.onnx con los mismos pasos que
docs/trabajador.js sobre fotos de prueba y compara su IoU con el de resultados/resultados_prueba.csv.
Necesita un paquete más: pip install onnxruntime

    python verificacion/comparar_app.py        150 fotos al azar
    python verificacion/comparar_app.py 500    las que se pidan
"""
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import utilidades as U
import evaluacion as E

TAU, CONF_MINIMA, NMS = 0.10, 0.05, 0.7
TIPOS = 7


def suprimir(cajas, conf):
    """NMS: se queda con la caja de mayor confianza entre las que se parecen demasiado."""
    orden, elegidas = list(np.argsort(-conf)), []
    area = (cajas[:, 2] - cajas[:, 0]) * (cajas[:, 3] - cajas[:, 1])
    while orden:
        i = orden.pop(0)
        elegidas.append(i)
        if orden:
            j = np.array(orden)
            ancho = np.maximum(0, np.minimum(cajas[i, 2], cajas[j, 2]) - np.maximum(cajas[i, 0], cajas[j, 0]))
            alto = np.maximum(0, np.minimum(cajas[i, 3], cajas[j, 3]) - np.maximum(cajas[i, 1], cajas[j, 1]))
            comun = ancho * alto
            orden = list(j[comun / (area[i] + area[j] - comun + 1e-9) <= NMS])
    return elegidas


def zona_danada(sesion, bgr):
    """Unión de las máscaras con confianza de TAU o más, como la calcula la app."""
    h, w = bgr.shape[:2]
    H, W = int(np.ceil(h / 32) * 32), int(np.ceil(w / 32) * 32)
    arriba, izq = int(round((H - h) / 2 - 0.1)), int(round((W - w) / 2 - 0.1))
    entrada = np.full((H, W, 3), 114, np.uint8)
    entrada[arriba:arriba + h, izq:izq + w] = bgr
    tensor = entrada[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
    det, proto = sesion.run(None, {sesion.get_inputs()[0].name: np.ascontiguousarray(tensor)})
    det, proto = det[0].T, proto[0]
    conf, tipo = det[:, 4:4 + TIPOS].max(1), det[:, 4:4 + TIPOS].argmax(1)
    ok = conf > CONF_MINIMA
    det, conf, tipo = det[ok], conf[ok], tipo[ok]
    cajas = np.concatenate([det[:, :2] - det[:, 2:4] / 2, det[:, :2] + det[:, 2:4] / 2], 1)
    union = np.zeros((H, W), bool)
    for t in np.unique(tipo):
        indices = np.flatnonzero(tipo == t)
        for i in indices[suprimir(cajas[indices], conf[indices])]:
            if conf[i] < TAU:
                continue
            mascara = cv2.resize(np.tensordot(det[i, 4 + TIPOS:], proto, 1), (W, H), interpolation=cv2.INTER_LINEAR) > 0
            x1, y1, x2, y2 = [max(0, int(round(v))) for v in cajas[i]]
            union[y1:y2, x1:x2] |= mascara[y1:y2, x1:x2]
    return union[arriba:arriba + h, izq:izq + w]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cuantas = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    sesion = ort.InferenceSession(os.path.join(BASE, "docs", "modelo.onnx"), providers=["CPUExecutionProvider"])
    entrenamiento, validacion = U.cargar_anotaciones(E.DIR_DATOS)
    anotaciones = {**entrenamiento, **validacion}
    particion = pd.read_csv(os.path.join(BASE, "particion.csv"))
    prueba = particion[particion["conjunto"] == "test"].sample(cuantas, random_state=7)
    oficial = pd.read_csv(os.path.join(BASE, "resultados", "resultados_prueba.csv")).set_index("nombre")["iou_yolo"]
    app = {f["nombre"]: U.iou(zona_danada(sesion, U.leer_imagen(E.ruta_reducida(f))), E.verdad_union(f, anotaciones))
           for f in prueba.to_dict("records")}
    tabla = pd.DataFrame({"app": pd.Series(app), "cuaderno": oficial.loc[list(app)]})
    dif = (tabla["app"] - tabla["cuaderno"]).abs()
    print("%d fotos de prueba | IoU medio de la app %.4f | del cuaderno %.4f" % (cuantas, tabla["app"].mean(), tabla["cuaderno"].mean()))
    print("diferencia por foto: media %.4f, máxima %.4f" % (dif.mean(), dif.max()))


if __name__ == "__main__":
    main()
