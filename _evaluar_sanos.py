# -*- coding: utf-8 -*-
"""
Mide las falsas alarmas en autos sin daño, que VehiDE no trae. Usa 100 fotos al azar (semilla 2026)
de la parte de prueba de Stanford Cars, un conjunto público de fotos de autos (autos_sanos_lista.csv).

    python _evaluar_sanos.py                    con los pesos de modelo/best.pt
    python _evaluar_sanos.py --device cpu       sin GPU

La primera vez descarga las fotos en ../datos/autos_sanos (unos 3 minutos).
"""
import argparse
import csv
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

import utilidades as U
import evaluacion as E

LISTA = os.path.join(E.BASE, "autos_sanos_lista.csv")
DIR_SANOS = os.path.join(E.DIR_DATOS, "autos_sanos")
DIR_RES = os.path.join(E.BASE, "resultados")
API = "https://datasets-server.huggingface.co/rows?dataset=tanganke%%2Fstanford_cars&config=default&split=test&offset=%s&length=1"
TAUS = [0.10, 0.25, 0.50]


def descargar(indice, ruta):
    """Baja una foto por su número de fila en Stanford Cars; si el servidor pide esperar, reintenta."""
    for _ in range(10):
        try:
            with urllib.request.urlopen(API % indice, timeout=60) as r:
                origen = json.load(r)["rows"][0]["row"]["image"]["src"]
            urllib.request.urlretrieve(origen, ruta)
            return
        except urllib.error.HTTPError:
            time.sleep(8)
    raise SystemExit("No se pudo descargar la foto %s" % indice)


def leer_reducida(ruta):
    """Foto en BGR reducida a 640 de lado mayor, igual que las de VehiDE."""
    bgr = U.leer_imagen(ruta)
    alto, ancho = U.tamano_evaluacion(*bgr.shape[:2])
    return cv2.resize(bgr, (ancho, alto), interpolation=cv2.INTER_AREA) if (alto, ancho) != bgr.shape[:2] else bgr


def fotos():
    """Lista de fotos; descarga las que falten."""
    with io.open(LISTA, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    os.makedirs(DIR_SANOS, exist_ok=True)
    for fila in filas:
        fila["ruta"] = os.path.join(DIR_SANOS, fila["archivo"])
        if not os.path.exists(fila["ruta"]):
            descargar(fila["indice"], fila["ruta"])
    return filas


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--pesos", default=os.path.join(E.BASE, "modelo", "best.pt"))
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    with io.open(os.path.join(DIR_RES, "umbral_validacion.json"), encoding="utf-8") as f:
        tau = json.load(f)["tau"]

    from ultralytics import YOLO
    modelo = YOLO(args.pesos)
    salida, tipos, mayores = [], {}, []
    for fila in fotos():
        mascaras, clases, confs, _ = E.predecir(modelo, leer_reducida(fila["ruta"]), device=args.device)
        elegidas = confs >= tau
        for c in sorted(set(clases[elegidas])):
            tipos[U.NOMBRES_ES[c]] = tipos.get(U.NOMBRES_ES[c], 0) + 1
        mejor = int(np.argmax(confs)) if len(confs) else -1
        mayores.append(float(confs[mejor]) if mejor >= 0 else 0.0)
        salida.append({"archivo": fila["archivo"], "auto": fila["auto"], "detecciones": int(elegidas.sum()),
                       "area_pct": round(100 * float((E.union_desde(mascaras, confs, tau) > 0).mean()), 2),
                       "confianza_mayor": round(float(confs[mejor]), 3) if mejor >= 0 else 0.0,
                       "tipo_mayor": U.NOMBRES_ES[clases[mejor]] if mejor >= 0 else ""})

    with io.open(os.path.join(DIR_RES, "autos_sanos.csv"), "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=list(salida[0]))
        escritor.writeheader()
        escritor.writerows(salida)
    con = sum(r["detecciones"] > 0 for r in salida)
    resumen = {"tau": tau, "fotos": len(salida), "con_alguna_deteccion": con,
               "area_media_pct": float(np.mean([r["area_pct"] for r in salida])),
               "area_mediana_pct": float(np.median([r["area_pct"] for r in salida])),
               "con_alguna_deteccion_por_tau": {"%.2f" % t: sum(m >= t for m in mayores) for t in TAUS},
               "fotos_por_tipo": dict(sorted(tipos.items(), key=lambda kv: -kv[1]))}
    with io.open(os.path.join(DIR_RES, "autos_sanos.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=1)
    print("Autos sin daño: %d fotos, %d con alguna detección (%.0f %%), área marcada media %.1f %%" % (
        len(salida), con, 100 * con / len(salida), resumen["area_media_pct"]))
    print("Con alguna detección según tau:", resumen["con_alguna_deteccion_por_tau"])
    print("Tipos marcados:", resumen["fotos_por_tipo"])


if __name__ == "__main__":
    main()
