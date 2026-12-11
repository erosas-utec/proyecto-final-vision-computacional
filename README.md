# Segmentación de daños en vehículos siniestrados con YOLO11-seg

Proyecto final del curso MCD8012 Visión Computacional (Maestría en Ciencia de Datos e IA, UTEC).

**Grupo 1:** Roger Reategui, Erick Rosas, Yemar Puma, Alexander Quispe, Rodrigo Zambrano

A partir de una foto de un vehículo siniestrado, el sistema marca las zonas dañadas, indica el tipo de cada daño (rayadura, abolladura, desgarro, pieza faltante, faro roto, perforación o vidrio roto) con su confianza y calcula qué porcentaje de la foto ocupa el daño. Está pensado como apoyo al perito.

![Etapas del sistema](figuras/00_diagrama.png)

## Resultado

IoU de la máscara de daño en las 1,800 fotos de prueba:

| Método | IoU medio | Mediana del IoU | Fotos con IoU ≥ 0.5 |
|---|---|---|---|
| Marcar toda la foto como daño | 0.196 | 0.118 | 10.3 % |
| Saturación HSV + Otsu | 0.174 | 0.105 | 7.5 % |
| Gradiente Sobel + Otsu | 0.156 | 0.112 | 3.4 % |
| **YOLO11n-seg (τ = 0.10)** | 0.448 | 0.456 | 45.9 % |

![Un acierto y un error](figuras/04_acierto_error.png)

*Verde: daño anotado. Azul: detección correcta. Rojo: falsa alarma. Naranja: daño no detectado.*

El paso a paso, con el análisis y las figuras, está en [`ProyectoFinal_Grupo1.ipynb`](ProyectoFinal_Grupo1.ipynb), que se puede leer sin ejecutar nada. Si GitHub no muestra el cuaderno, se abre en [nbviewer](https://nbviewer.org/github/erosas-utec/proyecto-final-vision-computacional/blob/main/ProyectoFinal_Grupo1.ipynb).

## La app

**[peritaje-vision-utec.github.io](https://peritaje-vision-utec.github.io)**

![La app en el celular: inicio, portada y resultado](figuras/app.jpg)

Se toma una foto con el celular y la app marca los daños, dice de qué tipo es cada uno y cuánto ocupa. El modelo corre en el mismo celular, dentro del navegador, así que la foto no se envía a ningún servidor. Después de abrirla una vez también funciona sin internet. En 150 fotos de prueba al azar dio un IoU medio de 0.420; el cuaderno, en esas mismas fotos, 0.421.

Para abrirla desde una copia del repositorio:

```
python -m http.server 8000 --directory docs
```

y entrar a `http://localhost:8000`.

## Qué hay en el repositorio

| Archivo o carpeta | Qué es |
|---|---|
| `ProyectoFinal_Grupo1.ipynb` | Cuaderno principal, ya ejecutado: datos, entrenamiento, umbral, resultados y diagnóstico |
| `demo_peritaje.ipynb` | Demo: analiza una foto y, si es de prueba, la compara con la anotación |
| `docs/` | La app: página web, modelo en formato ONNX y fotos de ejemplo |
| `_preparar_app.py` | Convierte el modelo y prepara las fotos de la app |
| `_preparar_yolo.py` | Partición por sesión de fotos, imágenes reducidas a 640 y etiquetas YOLO |
| `entrenar_yolo.py` | Entrenamiento de YOLO11n-seg |
| `_evaluar_baseline.py`, `_evaluar_yolo.py` | Evaluación de las líneas base y del modelo |
| `_evaluar_sanos.py`, `autos_sanos_lista.csv` | Falsas alarmas en 100 fotos de autos sin daño |
| `utilidades.py`, `evaluacion.py` | Funciones compartidas |
| `verificacion/` | Recálculo del IoU de prueba con un programa aparte y comparación de la app con el cuaderno |
| `particion.csv` | Conjunto asignado a cada foto, su sesión y el motivo si fue excluida |
| `resultados/`, `figuras/` | Métricas en CSV y JSON, y figuras |
| `modelo/best.pt` | Pesos del modelo entrenado (unos 6 MB) |

## Cómo usarlo

### 1. Instalación

Con Python 3.10, 3.11 o 3.12, en Windows:

```
git clone https://github.com/erosas-utec/proyecto-final-vision-computacional
cd proyecto-final-vision-computacional
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Eso instala la versión sin GPU, que alcanza para todo menos para entrenar. Con una tarjeta NVIDIA conviene cambiar `cpu` por `cu121` en la línea de `torch`; nosotros usamos una GTX 1050 Ti. En Mac o Linux, el entorno se activa con `source .venv/bin/activate` y `torch` se instala sin `--index-url`.

Los cuadernos se abren en VS Code eligiendo como kernel el Python de `.venv`. Para usar Jupyter en el navegador, primero `python -m ipykernel install --user --name grupo1`, después `jupyter notebook` y ahí elegir el kernel `grupo1`.

### 2. Prueba rápida con una foto

No necesita descargar el dataset:

```
yolo segment predict model=modelo/best.pt source=mi_foto.jpg imgsz=640 conf=0.10
```

La foto con los daños marcados queda en la carpeta que indica el mensaje final.

### 3. Datos (para la demo y para reproducir los resultados)

VehiDE pesa 2.25 GB y se descarga de Kaggle. Va en una carpeta `datos` al lado del repositorio, no adentro:

```
mkdir ..\datos
curl.exe -L -o ..\datos\vehide.zip "https://www.kaggle.com/api/v1/datasets/download/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection"
tar -xf ..\datos\vehide.zip -C ..\datos
python _preparar_yolo.py
```

Debe quedar así:

```
datos/
    0Train_via_annos.json
    0Val_via_annos.json
    image/image/
    validation/validation/
    yolo_vehide/              la crea _preparar_yolo.py en unos 8 minutos
proyecto-final-vision-computacional/
```

Los avisos `Corrupt JPEG data` que aparecen al preparar son normales: son archivos dañados de VehiDE que el script retira.

Con esto ya corre `demo_peritaje.ipynb` (la celda de autos sin daño usa las fotos que baja `_evaluar_sanos.py`). Para volver a ejecutar `ProyectoFinal_Grupo1.ipynb` y `verificacion/recalcular_iou.py` hace falta además el paso 4, que crea las máscaras de `resultados/mascaras_prueba/`.

### 4. Volver a evaluar con nuestros pesos

```
python _evaluar_baseline.py
python _evaluar_yolo.py val --pesos modelo/best.pt
python _evaluar_yolo.py test --pesos modelo/best.pt
python _evaluar_yolo.py map --pesos modelo/best.pt
python _evaluar_sanos.py
```

El primero tarda unos 4 minutos. `val` elige el umbral en validación, `test` calcula las métricas en prueba con ese umbral y `map`, el mAP@0.5 de máscara por tipo de daño. El último mide las falsas alarmas en autos sin daño; la primera vez descarga las 100 fotos. Sin GPU todo el paso tarda cerca de media hora y el IoU medio sale 0.447 en vez de 0.448, por redondeos.

### 5. Volver a entrenar (opcional)

```
python entrenar_yolo.py completo
copy runs\yolo11n_seg_vehide\weights\best.pt modelo\best.pt
copy runs\yolo11n_seg_vehide\results.csv resultados\entrenamiento.csv
```

Son 15 épocas, unas 5.1 horas en una GTX 1050 Ti. Después se repite el paso 4.

## Cómo separamos los datos

Las fotos de un mismo siniestro se parecen mucho, así que la unidad de partición es la sesión de fotos (tomas separadas por 10 minutos o menos) y no la imagen. También agrupamos las fotos con otros formatos de nombre, retiramos miniaturas, casi duplicados y archivos dañados, y dejamos en prueba solo fotos cuyo nombre trae la fecha o un identificador del vehículo.

Quedaron 9,764 fotos de entrenamiento, 1,994 de validación y 1,800 de prueba. `_preparar_yolo.py` comprueba que ninguna sesión ni ningún duplicado detectado quede en dos conjuntos.

## Limitaciones

- Falla sobre todo en los daños pequeños: en prueba detectó el 16 % de los que ocupan menos del 1 % de la foto y el 58 % de los que ocupan 5 % o más.
- No sirve para decidir si un auto está sano: en 100 fotos de autos sin daño (Stanford Cars) marcó algo en 68, porque VehiDE no trae ejemplos sin daño.
- El porcentaje es respecto de la foto y no del vehículo: cambia con la distancia y el encuadre.
- Si un mismo auto fue fotografiado en días distintos, la partición por sesión no lo detecta.

## Datos y licencias

Las fotos y las anotaciones son de VehiDE (Huynh et al., 2023), en la distribución publicada en [Kaggle](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection). Las usamos con fines académicos y no redistribuimos el dataset: solo aparecen unas pocas en las figuras y seis en la app, con los datos del perito y las placas tapados. Los autos sin daño son de Stanford Cars (Krause et al., 2013), en la copia de [Hugging Face](https://huggingface.co/datasets/tanganke/stanford_cars). Los pesos de `modelo/best.pt` parten de YOLO11n-seg de Ultralytics, que tiene licencia AGPL-3.0. La app usa ONNX Runtime Web (licencia MIT) y la tipografía Urbanist (licencia SIL OFL).
