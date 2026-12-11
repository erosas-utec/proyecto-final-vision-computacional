# -*- coding: utf-8 -*-
"""
Ajusta YOLO11n-seg (preentrenado en COCO) a los 7 tipos de daño de VehiDE.

Uso:
    python entrenar_yolo.py piloto     una época con el 10 % de entrenamiento, para revisar memoria y pérdidas
    python entrenar_yolo.py completo   15 épocas; las 3 últimas sin mosaico
    python entrenar_yolo.py reanudar   continúa el entrenamiento completo si se cortó
"""
import argparse
import ctypes
import os
from pathlib import Path

from ultralytics import YOLO, settings

BASE = Path(__file__).resolve().parent
DATOS = (BASE.parent / "datos" / "yolo_vehide" / "data.yaml").resolve()
DIR_MODELO = BASE / "modelo"

COMUN = dict(
    data=str(DATOS),
    imgsz=640,
    batch=8,
    workers=2,
    seed=2026,
    amp=True,
    plots=True,
    project=str(BASE / "runs"),
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("modo", choices=("piloto", "completo", "reanudar"))
    modo = parser.parse_args().modo
    if os.name == "nt":
        # evita que Windows se suspenda mientras entrena
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)
    # no envía estadísticas de uso a Ultralytics
    settings.update({"sync": False})

    # descarga los pesos preentrenados en modelo/
    DIR_MODELO.mkdir(exist_ok=True)
    os.chdir(DIR_MODELO)

    if modo == "reanudar":
        # sigue desde la última época guardada
        corrida = BASE / "runs" / "yolo11n_seg_vehide"
        ultimo = corrida / "weights" / "last.pt"
        resultados = corrida / "results.csv"
        epocas_hechas = max(0, len(resultados.read_text(encoding="utf-8").strip().splitlines()) - 1) if resultados.exists() else 0
        if not ultimo.exists():
            print("No hay last.pt; no hay nada que reanudar.")
        elif epocas_hechas >= 15:
            print("El entrenamiento ya terminó (%d épocas); no se reanuda." % epocas_hechas)
        else:
            print("Reanudando desde la época %d." % epocas_hechas)
            YOLO(str(ultimo)).train(resume=True)
        return

    fotos = len(list((DATOS.parent / "images" / "train").glob("*.jpg")))
    if fotos < 9764:
        raise SystemExit("Hay %d fotos de entrenamiento y deben ser 9,764. Corre antes _preparar_yolo.py." % fotos)

    modelo = YOLO("yolo11n-seg.pt")

    if modo == "piloto":
        modelo.train(name="piloto", exist_ok=True, epochs=1, fraction=0.1, **COMUN)
    else:
        # 15 épocas, las 3 últimas sin mosaico
        modelo.train(name="yolo11n_seg_vehide", exist_ok=False, epochs=15, close_mosaic=3,
                     warmup_epochs=1, patience=100, **COMUN)


if __name__ == "__main__":
    main()
