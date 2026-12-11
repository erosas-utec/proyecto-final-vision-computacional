# -*- coding: utf-8 -*-
"""
Evaluación de YOLO11n-seg a la resolución de evaluación (640 de lado mayor).

    python _evaluar_yolo.py val     tabla de umbrales en validación y elección de tau
    python _evaluar_yolo.py test    métricas en prueba con el tau elegido en validación
    python _evaluar_yolo.py map     mask mAP50 por tipo de daño en prueba (model.val)

Opciones: --pesos RUTA, --limite N (solo las primeras N imágenes, para depurar), --device cpu
"""
import argparse
import csv
import io
import json
import os
import shutil
import sys

import numpy as np
import cv2

import utilidades as U
import evaluacion as E

PESOS = os.path.join(E.BASE, "runs", "yolo11n_seg_vehide", "weights", "best.pt")
TAUS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.65]
MARGEN_TAU = 0.005        # los tau a esta distancia o menos del mejor IoU se consideran empatados
DIR_RES = os.path.join(E.BASE, "resultados")


def elegir_tau(tabla):
    """Criterio, solo con validación: el tau con mayor IoU medio por imagen; entre los que quedan a
    MARGEN_TAU o menos de ese máximo, el de mayor F1 por daño."""
    mejor = max(f["iou_medio"] for f in tabla)
    candidatos = [f for f in tabla if f["iou_medio"] >= mejor - MARGEN_TAU]
    return max(candidatos, key=lambda f: (f["f1"], f["iou_medio"]))


def evaluar_validacion(modelo, filas, anotaciones, device):
    acumulado = {t: {"iou": [], "dice": [], "tp": 0, "fp": 0, "fn": 0, "tp_sc": 0, "fp_sc": 0, "fn_sc": 0} for t in TAUS}
    for i, fila in enumerate(filas):
        verdad = E.verdad_union(fila, anotaciones)
        instancias = E.verdad_instancias(fila, anotaciones)
        mascaras, clases, confs, _ = E.predecir(modelo, E.ruta_reducida(fila), device=device)
        if mascaras.shape[1:] != verdad.shape:
            raise ValueError("Tamaños distintos en %s: %s frente a %s" % (fila["nombre"], mascaras.shape[1:], verdad.shape))
        for t in TAUS:
            union = E.union_desde(mascaras, confs, t)
            acumulado[t]["iou"].append(float(U.iou(union, verdad)))
            acumulado[t]["dice"].append(float(U.dice(union, verdad)))
            tp, fp, fn = E.emparejar(mascaras, clases, confs, instancias, t, misma_clase=True)
            acumulado[t]["tp"] += tp; acumulado[t]["fp"] += fp; acumulado[t]["fn"] += fn
            tp, fp, fn = E.emparejar(mascaras, clases, confs, instancias, t, misma_clase=False)
            acumulado[t]["tp_sc"] += tp; acumulado[t]["fp_sc"] += fp; acumulado[t]["fn_sc"] += fn
        if (i + 1) % 250 == 0:
            print("   %d de %d" % (i + 1, len(filas)), flush=True)
    tabla = []
    for t in TAUS:
        a = acumulado[t]
        p, r, f1 = E.resumen_conteos(a["tp"], a["fp"], a["fn"])
        _, r_sc, _ = E.resumen_conteos(a["tp_sc"], a["fp_sc"], a["fn_sc"])
        tabla.append({"tau": t, "iou_medio": float(np.mean(a["iou"])), "iou_mediana": float(np.median(a["iou"])),
                      "dice_medio": float(np.mean(a["dice"])), "tp": a["tp"], "fp": a["fp"], "fn": a["fn"],
                      "precision": p, "recall": r, "f1": f1, "recall_sin_clase": r_sc})
    return tabla


def evaluar_prueba(modelo, filas, anotaciones, tau, device, sufijo=""):
    baseline = {}
    ruta_base = os.path.join(DIR_RES, "baseline_prueba.csv")
    if os.path.exists(ruta_base):
        with io.open(ruta_base, encoding="utf-8") as f:
            baseline = {r["nombre"]: r for r in csv.DictReader(f)}
    dir_mascaras = os.path.join(DIR_RES, "mascaras_prueba" + sufijo)
    if os.path.isdir(dir_mascaras):
        for archivo in os.listdir(dir_mascaras):
            os.remove(os.path.join(dir_mascaras, archivo))
    os.makedirs(dir_mascaras, exist_ok=True)
    n_tipos = len(U.NOMBRES_ES)
    matriz = np.zeros((n_tipos + 1, n_tipos + 1), int)
    salida, danos = [], []
    for i, fila in enumerate(filas):
        verdad = E.verdad_union(fila, anotaciones)
        instancias = E.verdad_instancias(fila, anotaciones)
        mascaras, clases, confs, ms = E.predecir(modelo, E.ruta_reducida(fila), device=device)
        union = E.union_desde(mascaras, confs, tau)
        stem = os.path.splitext(fila["nombre"])[0]
        ok, buffer = cv2.imencode(".png", union)
        buffer.tofile(os.path.join(dir_mascaras, stem + ".png"))
        tp, fp, fn = E.emparejar(mascaras, clases, confs, instancias, tau, misma_clase=True)
        tp_sc, fp_sc, fn_sc = E.emparejar(mascaras, clases, confs, instancias, tau, misma_clase=False)
        matriz += E.matriz_confusion(mascaras, clases, confs, instancias, tau, n_tipos)
        _, _, sin_pareja = E.emparejar_detalle(mascaras, clases, confs, instancias, tau)
        for j, (clase, mascara) in enumerate(instancias):
            danos.append({"nombre": fila["nombre"], "tipo": U.NOMBRES_ES[clase], "area": round(float(mascara.mean()), 6),
                          "detectado": int(j not in sin_pareja),
                          "cubierto": round(float((mascara & (union > 0)).sum() / mascara.sum()), 6)})
        fraccion = float((verdad > 0).mean())
        registro = {"nombre": fila["nombre"], "sesion": fila["sesion"], "fraccion_danada": round(fraccion, 6),
                    "tramo": E.tramo_area(fraccion), "iou_yolo": round(float(U.iou(union, verdad)), 6),
                    "dice_yolo": round(float(U.dice(union, verdad)), 6), "area_yolo": round(float((union > 0).mean()), 6),
                    "detecciones": int((confs >= tau).sum()), "referencias": len(instancias),
                    "tp": tp, "fp": fp, "fn": fn, "tp_sin_clase": tp_sc, "ms": round(ms, 1)}
        if fila["nombre"] in baseline:
            for clave in ("iou_trivial", "dice_trivial", "iou_saturacion", "dice_saturacion",
                          "iou_gradiente", "dice_gradiente"):
                registro[clave] = float(baseline[fila["nombre"]][clave])
        salida.append(registro)
        if (i + 1) % 250 == 0:
            print("   %d de %d" % (i + 1, len(filas)), flush=True)
    with io.open(os.path.join(DIR_RES, "matriz_confusion%s.csv" % sufijo), "w", encoding="utf-8", newline="") as f:
        escritor = csv.writer(f)
        escritor.writerow(["anotado \\ predicho"] + list(U.NOMBRES_ES) + ["no detectado"])
        for nombre_fila, valores in zip(list(U.NOMBRES_ES) + ["sin daño anotado"], matriz):
            escritor.writerow([nombre_fila] + valores.tolist())
    with io.open(os.path.join(DIR_RES, "danos_prueba%s.csv" % sufijo), "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=list(danos[0]))
        escritor.writeheader()
        escritor.writerows(danos)
    return salida


def resumir_prueba(salida, tau):
    resumen = {"tau": tau, "imagenes": len(salida), "metodos": {}}
    for metodo in ("trivial", "saturacion", "gradiente", "yolo"):
        if "iou_" + metodo not in salida[0]:
            continue
        ious = np.array([r["iou_" + metodo] for r in salida])
        dices = np.array([r["dice_" + metodo] for r in salida])
        resumen["metodos"][metodo] = {"iou_medio": float(ious.mean()), "iou_mediana": float(np.median(ious)),
                                      "dice_medio": float(dices.mean()), "pct_iou_05": float(100 * (ious >= 0.5).mean()),
                                      "pct_iou_03": float(100 * (ious > 0.3).mean())}
    tramos = {}
    for r in salida:
        tramos.setdefault(r["tramo"], []).append(r)
    resumen["por_tramo"] = {t: {"imagenes": len(v), "iou_yolo": float(np.mean([r["iou_yolo"] for r in v])),
                                "iou_trivial": float(np.mean([r.get("iou_trivial", np.nan) for r in v]))}
                            for t, v in tramos.items()}
    tp = sum(r["tp"] for r in salida); fp = sum(r["fp"] for r in salida); fn = sum(r["fn"] for r in salida)
    p, rec, f1 = E.resumen_conteos(tp, fp, fn)
    tp_sc = sum(r["tp_sin_clase"] for r in salida)
    referencias = sum(r["referencias"] for r in salida)
    resumen["instancias"] = {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": rec, "f1": f1,
                             "recall_sin_clase": tp_sc / referencias if referencias else 0.0}
    with io.open(os.path.join(DIR_RES, "baseline_resumen.json"), encoding="utf-8") as f:
        area_media = json.load(f)["area_media_train_pct"] / 100.0
    errores = np.array([abs(r["area_yolo"] - r["fraccion_danada"]) for r in salida])
    errores_ref = np.array([abs(area_media - r["fraccion_danada"]) for r in salida])
    resumen["area"] = {"error_medio_yolo_pp": float(100 * errores.mean()),
                       "error_medio_referencia_pp": float(100 * errores_ref.mean()),
                       "area_media_train_pct": float(100 * area_media)}
    resumen["ms_mediana"] = float(np.median([r["ms"] for r in salida[1:]])) if len(salida) > 1 else None
    return resumen


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("etapa", choices=("val", "test", "map"))
    parser.add_argument("--pesos", default=PESOS)
    parser.add_argument("--limite", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.etapa == "map" and args.limite:
        parser.error("map evalúa siempre toda la prueba; no admite --limite")
    os.makedirs(DIR_RES, exist_ok=True)

    from ultralytics import YOLO
    modelo = YOLO(args.pesos)
    ann_train, ann_val = U.cargar_anotaciones(E.DIR_DATOS)
    anotaciones = dict(ann_train)
    anotaciones.update(ann_val)
    conjunto = "val" if args.etapa == "val" else "test"
    filas = [f for f in E.leer_particion() if f["conjunto"] == conjunto]
    if args.limite:
        filas = filas[:args.limite]
    sufijo = "_depuracion" if args.limite else ""

    if args.etapa == "val":
        tabla = evaluar_validacion(modelo, filas, anotaciones, args.device)
        elegido = elegir_tau(tabla)
        print("Validación (%d imágenes):" % len(filas))
        print("%5s %8s %8s %7s %6s %6s %6s %9s %7s %6s %9s" % ("tau", "IoU", "mediana", "Dice", "TP", "FP", "FN",
                                                                  "precision", "recall", "F1", "rec s/cl"))
        for f in tabla:
            print("%5.2f %8.4f %8.4f %7.4f %6d %6d %6d %9.3f %7.3f %6.3f %9.3f" % (
                f["tau"], f["iou_medio"], f["iou_mediana"], f["dice_medio"], f["tp"], f["fp"], f["fn"],
                f["precision"], f["recall"], f["f1"], f["recall_sin_clase"]))
        print("Tau elegido en validación:", elegido["tau"])
        with io.open(os.path.join(DIR_RES, "umbral_validacion%s.json" % sufijo), "w", encoding="utf-8") as f:
            json.dump({"tabla": tabla, "tau": elegido["tau"], "imagenes": len(filas),
                       "criterio": "mayor IoU medio en validación; entre los que quedan a %.3f o menos, el de mayor F1 por daño" % MARGEN_TAU},
                      f, ensure_ascii=False, indent=1)

    elif args.etapa == "test":
        with io.open(os.path.join(DIR_RES, "umbral_validacion%s.json" % sufijo), encoding="utf-8") as f:
            tau = json.load(f)["tau"]
        salida = evaluar_prueba(modelo, filas, anotaciones, tau, args.device, sufijo)
        with io.open(os.path.join(DIR_RES, "resultados_prueba%s.csv" % sufijo), "w", encoding="utf-8", newline="") as f:
            escritor = csv.DictWriter(f, fieldnames=list(salida[0]))
            escritor.writeheader()
            escritor.writerows(salida)
        resumen = resumir_prueba(salida, tau)
        with io.open(os.path.join(DIR_RES, "resumen_evaluacion%s.json" % sufijo), "w", encoding="utf-8") as f:
            json.dump(resumen, f, ensure_ascii=False, indent=1)
        print("Prueba (%d imágenes), tau = %.2f:" % (len(salida), tau))
        for metodo, m in resumen["metodos"].items():
            print("   %-10s IoU medio %.4f  mediana %.4f  Dice %.4f  IoU>=0.5 %.1f%%  IoU>0.3 %.1f%%" % (
                metodo, m["iou_medio"], m["iou_mediana"], m["dice_medio"], m["pct_iou_05"], m["pct_iou_03"]))
        print("   Instancias:", {k: round(v, 3) if isinstance(v, float) else v for k, v in resumen["instancias"].items()})
        print("   Área:", {k: round(v, 2) for k, v in resumen["area"].items()}, "| ms mediana:", resumen["ms_mediana"])
        for tramo, d in resumen["por_tramo"].items():
            print("   Tramo %-12s %4d imágenes  IoU YOLO %.3f  IoU trivial %.3f" % (tramo, d["imagenes"], d["iou_yolo"], d["iou_trivial"]))

    else:
        datos = os.path.join(E.DIR_YOLO, "data.yaml")
        metricas = modelo.val(data=datos, split="test", imgsz=U.LADO_EVALUACION, batch=8, conf=0.001, iou=0.7,
                              workers=0, plots=True, project=os.path.join(E.BASE, "runs"), name="val_prueba", exist_ok=True,
                              device=args.device, verbose=False)
        nombres = [U.NOMBRES_ES[i] for i in range(len(U.NOMBRES_ES))]
        por_clase = {nombres[int(c)]: float(ap) for c, ap in zip(metricas.seg.ap_class_index, metricas.seg.ap50)}
        resumen = {"mask_map50": float(metricas.seg.map50), "mask_map50_95": float(metricas.seg.map),
                   "box_map50": float(metricas.box.map50), "mask_ap50_por_tipo": por_clase}
        with io.open(os.path.join(DIR_RES, "map_prueba.json"), "w", encoding="utf-8") as f:
            json.dump(resumen, f, ensure_ascii=False, indent=1)
        curva = os.path.join(E.BASE, "runs", "val_prueba", "MaskPR_curve.png")
        if os.path.exists(curva):
            shutil.copyfile(curva, os.path.join(E.BASE, "figuras", "07_curva_precision_recall.png"))
        print("Mask mAP50 en prueba: %.4f | mAP50-95: %.4f | box mAP50: %.4f" % (
            resumen["mask_map50"], resumen["mask_map50_95"], resumen["box_map50"]))
        for nombre, ap in sorted(por_clase.items(), key=lambda kv: -kv[1]):
            print("   %-15s AP50 de máscara %.4f" % (nombre, ap))


if __name__ == "__main__":
    main()
