# -*- coding: utf-8 -*-
"""
Arma el dataset de segmentación para YOLO a partir de VehiDE.

1. Reproduce la partición por sesión del perfil y comprueba sus conteos.
2. Corrige las fugas encontradas después del perfil:
   - retira las miniaturas Thumbnail* (PNG de 204 x 153, copias reducidas o de baja resolución);
   - junta en una sola cronología las tres familias de nombres con fecha (DDMMAAAA_HHMMSS,
     AAAAMMDD_HHMMSS y los identificadores z<número>) con la ventana de 10 minutos;
   - pasa a entrenamiento las fotos con nombre solo numérico, que no traen fecha;
   - retira los casi duplicados por contenido (dHash) repartidos entre conjuntos y deja la copia de
     train (o la de val si no hay en train);
   - pasa a entrenamiento los archivos idénticos (MD5) que hayan quedado en conjuntos distintos.
3. Excluye archivos truncados y anotaciones en otra escala, y deja en prueba solo las fotos con
   fecha o identificador del vehículo en el nombre.
4. Escribe particion.csv y, en carpetas limpias, las imágenes reducidas a 640 de lado mayor,
   las etiquetas de segmentación (polígonos intersectados con el borde de la foto) y data.yaml.
5. Verifica que nada quede repartido entre conjuntos y que lo escrito en disco coincida con el CSV.

Uso: python _preparar_yolo.py
"""
import collections
import csv
import hashlib
import io
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import cv2
import yaml

import utilidades as U

BASE = os.path.dirname(os.path.abspath(__file__))
DIR_DATOS = os.path.join(os.path.dirname(BASE), "datos")
CARPETAS = {"train": os.path.join(DIR_DATOS, "image", "image"),
            "val": os.path.join(DIR_DATOS, "validation", "validation")}
DIR_YOLO = os.path.join(DIR_DATOS, "yolo_vehide")
DIR_TODAS = os.path.join(DIR_YOLO, "_todas")
FACTOR_FUERA_DE_ESCALA = 0.15   # un vértice que se sale más del 15 % del lado indica otra escala
DISTANCIA_DHASH = 3             # huellas a 3 bits o menos se consideran la misma foto


def procesar_imagen(tarea):
    """Lee una foto, la reduce a 640 de lado mayor y devuelve sus datos básicos."""
    nombre, ruta, destino = tarea
    datos = np.fromfile(ruta, dtype=np.uint8)
    crudo = datos.tobytes()
    info = {
        "nombre": nombre,
        "md5": hashlib.md5(crudo).hexdigest(),
        "es_png": crudo[:8] == b"\x89PNG\r\n\x1a\n",
        # busca el marcador de fin de un JPEG
        "fin_jpeg": b"\xff\xd9" in crudo[-4096:],
        "ancho": 0, "alto": 0, "leida": False, "dhash": 0,
    }
    bgr = cv2.imdecode(datos, cv2.IMREAD_COLOR)
    if bgr is None:
        return info
    alto, ancho = bgr.shape[:2]
    info.update(ancho=ancho, alto=alto, leida=True)
    alto_e, ancho_e = U.tamano_evaluacion(alto, ancho)
    if (alto_e, ancho_e) != (alto, ancho):
        bgr = cv2.resize(bgr, (ancho_e, alto_e), interpolation=cv2.INTER_AREA)
    info["dhash"] = U.dhash(bgr)
    U.guardar_imagen(destino, bgr, calidad=95)
    return info


def area_poligono(xs, ys):
    """Área de un polígono con la fórmula del lazo."""
    return 0.5 * abs(np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1)))


def linea_etiqueta(region, ancho, alto):
    """Convierte un polígono VIA a una línea de etiqueta de segmentación YOLO, o None si se descarta."""
    xs = np.array(region["all_x"], dtype=np.float64)
    ys = np.array(region["all_y"], dtype=np.float64)
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    xs, ys = U.recortar_poligono(xs, ys, ancho, alto)
    if len(xs) < 3 or len(set(zip(np.round(xs, 3).tolist(), np.round(ys, 3).tolist()))) < 3:
        return None
    if area_poligono(xs, ys) < 1.0:
        return None
    clase = U.CLASES_ORIGINALES.index(region["class"])
    coords = np.clip(np.stack([xs / ancho, ys / alto], axis=1), 0.0, 1.0).reshape(-1)
    return "%d %s" % (clase, " ".join("%.6f" % v for v in coords))


def fuera_de_escala(regiones, ancho, alto):
    """True si algún vértice se sale de la imagen más de lo que explica un error de borde."""
    for region in regiones:
        xs = np.array(region["all_x"], dtype=np.float64)
        ys = np.array(region["all_y"], dtype=np.float64)
        if len(xs) == 0:
            continue
        if xs.max() > ancho * (1 + FACTOR_FUERA_DE_ESCALA) or ys.max() > alto * (1 + FACTOR_FUERA_DE_ESCALA):
            return True
        if xs.min() < -ancho * FACTOR_FUERA_DE_ESCALA or ys.min() < -alto * FACTOR_FUERA_DE_ESCALA:
            return True
    return False


def grupos_casi_duplicados(nombres, huellas):
    """Grupos de fotos cuyas huellas dHash difieren en DISTANCIA_DHASH bits o menos.
    Se usan 4 bloques de 16 bits: dos huellas a 3 bits o menos comparten al menos un bloque."""
    padre = list(range(len(nombres)))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    for bloque in range(4):
        cubetas = collections.defaultdict(list)
        for i, h in enumerate(huellas):
            cubetas[(h >> (16 * bloque)) & 0xFFFF].append(i)
        for miembros in cubetas.values():
            # las cubetas muy grandes se saltan para no comparar miles de pares
            if len(miembros) < 2 or len(miembros) > 400:
                continue
            for a in range(len(miembros)):
                for b in range(a + 1, len(miembros)):
                    i, j = miembros[a], miembros[b]
                    if bin(huellas[i] ^ huellas[j]).count("1") <= DISTANCIA_DHASH:
                        padre[raiz(i)] = raiz(j)
    grupos = collections.defaultdict(list)
    for i, n in enumerate(nombres):
        grupos[raiz(i)].append(n)
    return [g for g in grupos.values() if len(g) > 1]


def mover_a_train(miembros, conjunto, motivo, texto):
    """Pasa a entrenamiento todas las fotos de un grupo que esté repartido entre conjuntos."""
    if len({conjunto[n] for n in miembros}) <= 1:
        return 0
    movidas = 0
    for n in miembros:
        if conjunto[n] != "train":
            conjunto[n] = "train"
            motivo[n] = texto
            movidas += 1
    return movidas


def pares_cercanos_cruzados(nombres, conjunto, ventana):
    """Cuenta pares consecutivos de la cronología a `ventana` segundos o menos en conjuntos distintos."""
    orden = sorted((U.instante_local(n), n) for n in nombres if U.instante_local(n) is not None)
    return sum(1 for (t0, a), (t1, b) in zip(orden, orden[1:]) if t1 - t0 <= ventana and conjunto[a] != conjunto[b])


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ann_train, ann_val = U.cargar_anotaciones(DIR_DATOS)
    anotaciones = dict(ann_train)
    anotaciones.update(ann_val)
    origen = {n: "train" for n in ann_train}
    origen.update({n: "val" for n in ann_val})

    # comprueba que estén todas las fotos originales antes de borrar nada
    faltan = sum(not os.path.exists(os.path.join(CARPETAS[origen[n]], n)) for n in anotaciones)
    if faltan:
        raise SystemExit("Faltan %d de las %d fotos originales de VehiDE en la carpeta datos. No se cambió nada." % (faltan, len(anotaciones)))

    # ------------------------------------------------------------ 1. partición del perfil
    split, sesion_de, n_grupos = U.particion_del_perfil(ann_train, ann_val)
    conteo_perfil = {p: len(v) for p, v in split.items()}
    print("1. Partición del perfil reproducida:", conteo_perfil, "| grupos:", n_grupos)
    if conteo_perfil != {"train": 9860, "val": 2092, "test": 1993} or n_grupos != 2390:
        raise SystemExit("La partición no coincide con la del perfil; no se sigue.")
    conjunto = {n: p for p, lista in split.items() for n in lista}

    # ------------------------------------------------------------ lectura y reducción de todas las fotos
    if os.path.isdir(DIR_YOLO):
        shutil.rmtree(DIR_YOLO)
    os.makedirs(DIR_TODAS)
    stems = collections.Counter(os.path.splitext(n)[0] for n in anotaciones)
    if any(c > 1 for c in stems.values()):
        raise SystemExit("Hay nombres que solo difieren en la extensión.")
    tareas = [(n, os.path.join(CARPETAS[origen[n]], n),
               os.path.join(DIR_TODAS, os.path.splitext(n)[0] + ".jpg")) for n in anotaciones]
    with ProcessPoolExecutor(max_workers=6) as ejecutor:
        info = {r["nombre"]: r for r in ejecutor.map(procesar_imagen, tareas, chunksize=32)}
    print("   Fotos leídas y reducidas:", sum(r["leida"] for r in info.values()), "de", len(info))

    motivo = {n: "" for n in anotaciones}
    excluida = set()

    # ------------------------------------------------------------ 2a. miniaturas
    miniaturas = [n for n in anotaciones if n.lower().startswith("thumbnail")]
    con_gemela = sum(1 for n in miniaturas if n[len("Thumbnail"):] in anotaciones)
    for n in miniaturas:
        motivo[n] = "miniatura 204x153 (copia reducida o baja resolucion)"
        excluida.add(n)
    print("2a. Miniaturas retiradas:", len(miniaturas), "| con su foto grande:", con_gemela)

    # ------------------------------------------------------------ 2b. truncadas y fuera de escala
    truncadas = [n for n in anotaciones if n not in excluida and
                 (not info[n]["leida"] or (not info[n]["es_png"] and not info[n]["fin_jpeg"]))]
    for n in truncadas:
        motivo[n] = "archivo truncado o ilegible"
        excluida.add(n)
    escala = [n for n in anotaciones if n not in excluida and
              fuera_de_escala(anotaciones[n]["regions"], info[n]["ancho"], info[n]["alto"])]
    for n in escala:
        motivo[n] = "anotacion fuera de escala"
        excluida.add(n)
    print("2b. Excluidas: truncadas o ilegibles", len(truncadas), "| anotación fuera de escala", len(escala))
    activos = [n for n in anotaciones if n not in excluida]

    # ------------------------------------------------------------ 2c. una sola cronología
    sesion_t = U.sesiones_linea_de_tiempo(activos)
    grupos_t = collections.defaultdict(list)
    for n, s in sesion_t.items():
        grupos_t[s].append(n)
        sesion_de[n] = s
    movidas_t = sum(mover_a_train(m, conjunto, motivo, "sesion de la cronologia movida a train")
                    for m in grupos_t.values())
    print("2c. Fotos con fecha en una sola cronología:", len(sesion_t), "en", len(grupos_t),
          "sesiones | fotos pasadas a train:", movidas_t)

    # ------------------------------------------------------------ 2d. nombres solo numéricos
    numericos = [n for n in activos if U.PATRON_NUMERO.match(n)]
    for n in numericos:
        sesion_de[n] = "numerico"
    movidas_num = mover_a_train(numericos, conjunto, motivo, "nombre numerico sin fecha movido a train")
    print("2d. Fotos con nombre numérico:", len(numericos), "| pasadas a train:", movidas_num)

    # ------------------------------------------------------------ 2e. casi duplicados y archivos idénticos
    grupos_d = grupos_casi_duplicados(activos, [info[n]["dhash"] for n in activos])
    # conserva la copia del conjunto de mayor prioridad (train, luego val) y retira las demás
    movidas_d = 0
    prioridad = {"train": 0, "val": 1, "test": 2}
    for g in grupos_d:
        if len({conjunto[n] for n in g}) <= 1:
            continue
        mejor = min(prioridad[conjunto[n]] for n in g)
        for n in g:
            if prioridad[conjunto[n]] > mejor:
                motivo[n] = "casi duplicado (dHash) de otra foto, retirado"
                excluida.add(n)
                movidas_d += 1
    por_md5 = collections.defaultdict(list)
    for n in activos:
        por_md5[info[n]["md5"]].append(n)
    movidas_md5 = sum(mover_a_train(g, conjunto, motivo, "archivo identico movido a train")
                      for g in por_md5.values() if len(g) > 1)
    print("2e. Grupos de casi duplicados:", len(grupos_d), "| copias retiradas de val o test:", movidas_d,
          "| movidas por archivo idéntico:", movidas_md5)

    # ------------------------------------------------------------ 2f. componentes combinadas
    # une sesiones y archivos idénticos, y pasa a train los grupos repartidos
    activos = [n for n in activos if n not in excluida]
    indice = {n: i for i, n in enumerate(activos)}
    padre = list(range(len(activos)))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    relaciones = collections.defaultdict(list)
    for n in activos:
        relaciones["s:" + sesion_de[n]].append(n)
    grupos_todos = list(relaciones.values()) + [[n for n in g if n in indice] for g in por_md5.values() if len(g) > 1]
    for g in grupos_todos:
        for n in g[1:]:
            padre[raiz(indice[n])] = raiz(indice[g[0]])
    componentes = collections.defaultdict(list)
    for n in activos:
        componentes[raiz(indice[n])].append(n)
    movidas_comp = sum(mover_a_train(c, conjunto, motivo, "componente repartida movida a train")
                       for c in componentes.values())
    print("2f. Componentes:", len(componentes), "| fotos pasadas a train en la pasada final:", movidas_comp)

    # ------------------------------------------------------------ 2g. prueba solo con fotos identificables
    # retira de prueba las fotos sin fecha ni identificador en el nombre
    sin_clave = [n for n in activos if conjunto[n] == "test" and not U.clave_verificable(n)]
    for n in sin_clave:
        motivo[n] = "prueba sin fecha ni vehiculo identificable en el nombre, retirada"
        excluida.add(n)
    print("2g. Fotos de prueba sin fecha ni identificador retiradas:", len(sin_clave))

    for n in excluida:
        conjunto[n] = "excluida"

    # ------------------------------------------------------------ 3. particion.csv
    final = collections.Counter(conjunto.values())
    print("3. Conteo final:", dict(final))
    with io.open(os.path.join(BASE, "particion.csv"), "w", encoding="utf-8", newline="") as f:
        escritor = csv.writer(f)
        escritor.writerow(["nombre", "conjunto", "sesion", "origen", "motivo", "ancho", "alto", "regiones", "md5"])
        for n in anotaciones:
            escritor.writerow([n, conjunto[n], sesion_de[n], origen[n], motivo[n], info[n]["ancho"],
                               info[n]["alto"], len(anotaciones[n]["regions"]), info[n]["md5"]])

    # ------------------------------------------------------------ 4. imágenes y etiquetas por conjunto
    descartados = collections.Counter()
    instancias = collections.Counter()
    for p in ("train", "val", "test"):
        os.makedirs(os.path.join(DIR_YOLO, "images", p))
        os.makedirs(os.path.join(DIR_YOLO, "labels", p))
    for n in anotaciones:
        p = conjunto[n]
        if p == "excluida":
            continue
        stem = os.path.splitext(n)[0]
        os.replace(os.path.join(DIR_TODAS, stem + ".jpg"), os.path.join(DIR_YOLO, "images", p, stem + ".jpg"))
        lineas = []
        for region in anotaciones[n]["regions"]:
            linea = linea_etiqueta(region, info[n]["ancho"], info[n]["alto"])
            if linea is None:
                descartados[p] += 1
            else:
                lineas.append(linea)
                instancias[p] += 1
        with io.open(os.path.join(DIR_YOLO, "labels", p, stem + ".txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lineas) + ("\n" if lineas else ""))
    shutil.rmtree(DIR_TODAS, ignore_errors=True)
    print("4. Instancias escritas:", dict(instancias), "| polígonos descartados:", dict(descartados))

    datos_yaml = {"train": "images/train", "val": "images/val", "test": "images/test",
                  "names": {i: U.NOMBRES_MODELO[c] for i, c in enumerate(U.CLASES_ORIGINALES)}}
    with io.open(os.path.join(DIR_YOLO, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(datos_yaml, f, allow_unicode=False, sort_keys=False)

    # ------------------------------------------------------------ 5. verificaciones
    vivos = {n: p for n, p in conjunto.items() if p != "excluida"}
    por_sesion = collections.defaultdict(set)
    for n, p in vivos.items():
        por_sesion[sesion_de[n]].add(p)
    sesiones_cruzadas = sum(1 for v in por_sesion.values() if len(v) > 1)
    cruces_tiempo = pares_cercanos_cruzados(list(vivos), vivos, U.VENTANA_SEGUNDOS)
    md5_cruzados = sum(1 for g in por_md5.values() if len({vivos[n] for n in g if n in vivos}) > 1)
    dhash_cruzados = sum(1 for g in grupos_d if len({vivos[n] for n in g if n in vivos}) > 1)
    coincide_disco = True
    for p in ("train", "val", "test"):
        esperados = sorted(os.path.splitext(n)[0] for n, c in vivos.items() if c == p)
        imagenes = sorted(os.path.splitext(a)[0] for a in os.listdir(os.path.join(DIR_YOLO, "images", p)))
        etiquetas = sorted(os.path.splitext(a)[0] for a in os.listdir(os.path.join(DIR_YOLO, "labels", p)))
        coincide_disco &= (esperados == imagenes == etiquetas)
    print("5. Verificación:")
    print("   Sesiones en más de un conjunto:", sesiones_cruzadas)
    print("   Pares a 10 min o menos en conjuntos distintos (cronología única):", cruces_tiempo)
    print("   Grupos de archivos idénticos en más de un conjunto:", md5_cruzados)
    print("   Grupos de casi duplicados en más de un conjunto:", dhash_cruzados)
    print("   Imágenes y etiquetas en disco iguales al CSV:", coincide_disco)

    resumen = {
        "particion_perfil": conteo_perfil, "grupos_perfil": n_grupos,
        "miniaturas_retiradas": len(miniaturas), "miniaturas_con_gemela": con_gemela,
        "truncadas": len(truncadas), "fuera_de_escala": len(escala),
        "fotos_cronologia": len(sesion_t), "sesiones_cronologia": len(grupos_t), "movidas_cronologia": movidas_t,
        "fotos_numericas": len(numericos), "movidas_numericas": movidas_num,
        "grupos_casi_duplicados": len(grupos_d), "movidas_casi_duplicados": movidas_d,
        "movidas_md5": movidas_md5, "movidas_componentes": movidas_comp,
        "prueba_sin_clave_retiradas": len(sin_clave), "conteo_final": dict(final),
        "instancias": dict(instancias), "poligonos_descartados": dict(descartados),
        "sesiones_cruzadas": sesiones_cruzadas, "pares_cruzados": cruces_tiempo,
        "md5_cruzados": md5_cruzados, "dhash_cruzados": dhash_cruzados, "disco_igual_csv": coincide_disco,
    }
    os.makedirs(os.path.join(BASE, "resultados"), exist_ok=True)
    with io.open(os.path.join(BASE, "resultados", "preparacion_resumen.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=1)
    if sesiones_cruzadas or cruces_tiempo or md5_cruzados or dhash_cruzados or not coincide_disco:
        raise SystemExit("Quedan cruces entre conjuntos o el disco no coincide; revisar antes de entrenar.")
    print("Listo: data.yaml, particion.csv y resultados/preparacion_resumen.json")


if __name__ == "__main__":
    main()
