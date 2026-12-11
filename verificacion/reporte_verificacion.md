# Verificación independiente de la segmentación

Evaluación de las máscaras predichas del modelo.

Se compararon **1800 fotos** por nombre.
**IoU medio propio** 0.447587607642. **IoU medio del proyecto** 0.447587593889.
Cada foto tiene el mismo peso en la media.

| Métrica | Diferencia absoluta máxima por foto | Fotos con diferencia > 0.001 |
|---|---:|---:|
| iou_yolo | 4.99649614571e-07 | 0 |
| dice_yolo | 4.99383425945e-07 | 0 |
| iou_trivial | 5.00000000001e-07 | 0 |

## Fotos con mayor diferencia absoluta de IoU del modelo

| Foto | IoU propio | IoU del proyecto | Diferencia absoluta |
|---|---:|---:|---:|
| 16012020_093550image925854.jpg | 0.383181499650 | 0.383181000000 | 4.99649614571e-07 |
| 31012020_080950image925828.jpg | 0.455092500750 | 0.455093000000 | 4.9924971901e-07 |
| 15012020_084549image375596.jpg | 0.516267501103 | 0.516268000000 | 4.98896778556e-07 |
| 16012020_095000image668540.jpg | 0.065056501161 | 0.065057000000 | 4.98839192953e-07 |
| 16012020_091418image272048.jpg | 0.196062501181 | 0.196063000000 | 4.98819128225e-07 |
| 31012020_085622image807035.jpg | 0.663462501252 | 0.663463000000 | 4.98748372935e-07 |
| 21122020_091751image156893.jpg | 0.151838498610 | 0.151838000000 | 4.98610048916e-07 |
| 31012020_094748image75359.jpg | 0.765749497777 | 0.765749000000 | 4.97776674213e-07 |
| 20012020_164907image934401.jpg | 0.498364502595 | 0.498365000000 | 4.97404536726e-07 |
| 16012020_095206image960345.jpg | 0.008429502641 | 0.008430000000 | 4.97359209371e-07 |

## Línea base trivial de toda la partición de prueba

Se cotejaron **1800 fotos** con `baseline_prueba.csv` usando la fracción de píxeles dañados.
Diferencia absoluta máxima **0.000000500000** (`31012020_080636image422864.jpg`).
**0 fotos** exceden el margen de redondeo a seis decimales (0.0000005, con tolerancia de punto flotante).
