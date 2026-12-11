# -*- coding: utf-8 -*-
"""
Líneas base sobre el conjunto de prueba del proyecto final.

1. Comprueba que el baseline clásico copiado del perfil da lo mismo que en el perfil
   (muestra de 400 imágenes de su partición, a 512 píxeles).
2. Calcula en la prueba nueva, a la resolución de evaluación (640):
   toda la foto como daño, saturación HSV con Otsu y gradiente Sobel con Otsu.
3. Calcula el porcentaje medio de área dañada en entrenamiento (referencia para el error de área).

Uso: python _evaluar_baseline.py
"""
import csv
import io
import json
import os
import random
import sys

import numpy as np
import cv2

import utilidades as U
import evaluacion as E


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ann_train, ann_val = U.cargar_anotaciones(E.DIR_DATOS)
    anotaciones = dict(ann_train)
    anotaciones.update(ann_val)
    origen = {n: "train" for n in ann_train}
    origen.update({n: "val" for n in ann_val})

    # comprueba que estén todas las fotos originales
    faltan = sum(not os.path.exists(os.path.join(E.CARPETAS_ORIGEN[origen[n]], n)) for n in anotaciones)
    if faltan:
        raise SystemExit("Faltan %d de las %d fotos originales de VehiDE en la carpeta datos." % (faltan, len(anotaciones)))

    # ------------------------------------------------------------ 1. fidelidad con el perfil
    split_perfil, _, _ = U.particion_del_perfil(ann_train, ann_val)
    muestra = random.Random(U.SEMILLA).sample(split_perfil["test"], 400)
    perfil = {"saturacion": {"iou": [], "dice": []}, "gradiente": {"iou": [], "dice": []}}
    for nombre in muestra:
        rgb, verdad = U.cargar_par(nombre, anotaciones, E.CARPETAS_ORIGEN[origen[nombre]])
        escala = 512.0 / max(rgb.shape[:2])
        if escala < 1:
            rgb = cv2.resize(rgb, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
            verdad = cv2.resize(verdad, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        for metodo, funcion in (("saturacion", U.segmentar_saturacion), ("gradiente", U.segmentar_gradiente)):
            prediccion = funcion(rgb)
            perfil[metodo]["iou"].append(U.iou(prediccion, verdad))
            perfil[metodo]["dice"].append(U.dice(prediccion, verdad))
    print("1. Muestra de 400 del perfil:")
    for metodo in perfil:
        print("   %-10s IoU %.4f  Dice %.4f" % (metodo, np.mean(perfil[metodo]["iou"]), np.mean(perfil[metodo]["dice"])))

    # ------------------------------------------------------------ 2. prueba nueva
    filas = [f for f in E.leer_particion() if f["conjunto"] == "test"]
    salida = []
    for i, fila in enumerate(filas):
        verdad = E.verdad_union(fila, anotaciones)
        fraccion = float((verdad > 0).mean())
        clasicos = E.baseline_clasico(E.ruta_original(fila), verdad.shape)
        registro = {"nombre": fila["nombre"], "sesion": fila["sesion"], "fraccion_danada": round(fraccion, 6),
                    "tramo": E.tramo_area(fraccion),
                    "iou_trivial": round(fraccion, 6), "dice_trivial": round(2 * fraccion / (1 + fraccion), 6)}
        for metodo, prediccion in clasicos.items():
            registro["iou_" + metodo] = round(float(U.iou(prediccion, verdad)), 6)
            registro["dice_" + metodo] = round(float(U.dice(prediccion, verdad)), 6)
            registro["area_" + metodo] = round(float((prediccion > 0).mean()), 6)
        salida.append(registro)
        if (i + 1) % 400 == 0:
            print("   %d de %d" % (i + 1, len(filas)))
    os.makedirs(os.path.join(E.BASE, "resultados"), exist_ok=True)
    with io.open(os.path.join(E.BASE, "resultados", "baseline_prueba.csv"), "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=list(salida[0]))
        escritor.writeheader()
        escritor.writerows(salida)

    print("2. Prueba nueva (%d imágenes), resolución de evaluación %d:" % (len(salida), U.LADO_EVALUACION))
    resumen = {"imagenes_prueba": len(salida)}
    for metodo in ("trivial", "saturacion", "gradiente"):
        ious = np.array([r["iou_" + metodo] for r in salida])
        dices = np.array([r["dice_" + metodo] for r in salida])
        resumen[metodo] = {"iou_medio": float(ious.mean()), "iou_mediana": float(np.median(ious)),
                           "dice_medio": float(dices.mean()), "pct_iou_05": float(100 * (ious >= 0.5).mean()),
                           "pct_iou_03": float(100 * (ious > 0.3).mean())}
        print("   %-10s IoU medio %.4f  mediana %.4f  Dice %.4f  IoU>=0.5 %.1f%%  IoU>0.3 %.1f%%" % (
            metodo, ious.mean(), np.median(ious), dices.mean(), 100 * (ious >= 0.5).mean(), 100 * (ious > 0.3).mean()))

    # ------------------------------------------------------------ 3. área media de entrenamiento
    fracciones = []
    for fila in E.leer_particion():
        if fila["conjunto"] == "train":
            fracciones.append(float((E.verdad_union(fila, anotaciones) > 0).mean()))
    resumen["area_media_train_pct"] = 100 * float(np.mean(fracciones))
    resumen["perfil_muestra_400"] = {m: {"iou": float(np.mean(v["iou"])), "dice": float(np.mean(v["dice"]))}
                                     for m, v in perfil.items()}
    print("3. Área dañada media en entrenamiento: %.2f %%" % resumen["area_media_train_pct"])
    with io.open(os.path.join(E.BASE, "resultados", "baseline_resumen.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=1)
    print("Listo: resultados/baseline_prueba.csv y resultados/baseline_resumen.json")


if __name__ == "__main__":
    main()
