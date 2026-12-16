<p align="center">
  <img src="title.png" alt="MercoIA" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/frutas-mora%20%C2%B7%20pi%C3%B1a%20%C2%B7%20banano-718C45?style=flat-square" alt="frutas">
  <img src="https://img.shields.io/badge/fotos-2417-43511C?style=flat-square" alt="fotos">
  <img src="https://img.shields.io/badge/recortes%20etiquetados-5385-f9a825?style=flat-square" alt="recortes etiquetados">
  <img src="https://img.shields.io/badge/segmentaci%C3%B3n-SAM%203-1565c0?style=flat-square" alt="SAM 3">
  <img src="https://img.shields.io/badge/PyTorch-2.13-ee4c2c?style=flat-square" alt="PyTorch">
</p>

Este repositorio es el **módulo de detección de enfermedades de MercoIA**: recibe la foto de un fruto de mora, piña o banano tomada con el celular y dice si está sano o enfermo; en mora indica además si es antracnosis o moho gris. Es el módulo que responde cuando alguien envía una foto de su cultivo por WhatsApp.

Aquí están las tres piezas del módulo:

- **Base de datos:** las etiquetas de 5 385 recortes de fruto revisados a mano con el agrónomo del proyecto, las 3 647 imágenes con que se entrenan los modelos y el código que arma la base a partir de las fotos (segmentación con SAM 3, etiquetado y revisión).
- **Modelos:** los pesos del clasificador de cada fruta, listos para usar.
- **Inferencia y evaluación:** el script que clasifica un recorte, las fotos reservadas para la prueba final y los resultados.

| Fruta | Modelo | Clases | F1 macro (validación cruzada) | Prueba final |
|---|---|---|---:|---:|
| Mora | Ensamble de 5 redes | antracnosis / moho gris / sana | 0,761 | 34 de 36 |
| Banano | Ensamble de 2 redes | enfermo / sano | 0,841 | 33 de 35 |
| Piña | ConvNeXt-Tiny | enferma / sana | 0,939 | 47 de 52 |

## Contenido

- [Inicio rápido](#inicio-rápido)
- [Base de datos](#base-de-datos)
- [Pipeline](#pipeline)
- [Modelos](#modelos)
- [Resultados](#resultados)
- [Limitaciones](#limitaciones)
- [Reproducir](#reproducir)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Proyecto y autoría](#proyecto-y-autoría)

## Inicio rápido

```bash
git clone https://github.com/Josebarr20/mercoia
cd mercoia
git lfs pull                       # pesos e imágenes están en Git LFS (2,9 GB)
conda create -n mercoia python=3.14
conda activate mercoia
pip install -r requirements.txt
```

Clasificar una imagen o una carpeta de **recortes** (un fruto sobre fondo blanco):

```bash
cd inferencia
# mora
python inferencia.py --pesos pesos/mora_efficientnet_v2_s.pth pesos/mora_dinov2_vitb14_ft.pth pesos/mora_dinov2_vitb14_ft_v3s2.pth pesos/mora_dinov2_vitb14_ft_v3.pth pesos/mora_dinov2_vitb14_ft_v4s2.pth --entrada mora_test
# banano
python inferencia.py --pesos pesos/banano_efficientnet_v2_s.pth pesos/banano_dinov2_vitb14_ft.pth --entrada banano_test
# piña
python inferencia.py --pesos pesos/pina_convnext_tiny.pth --entrada pina_test
```

- Con varios archivos en `--pesos` se promedian las probabilidades de las redes.
- Si la carpeta trae un `etiquetas.csv`, el script compara cada predicción con su etiqueta e informa la exactitud.
- Las redes DINOv2 descargan su código con `torch.hub` la primera vez, así que esa vez hace falta internet.
- Hace falta [Git LFS](https://git-lfs.com) para bajar los pesos y las imágenes.

## Base de datos

La base de datos son fotos de frutos tomadas con celular en cultivos y etiquetadas a mano con el agrónomo del proyecto. No incluye imágenes sintéticas. Un **recorte** es la imagen de un solo fruto sobre fondo blanco producida por SAM 3; de una foto salen uno o varios recortes.

| Fruta | Fotos | Días de captura | Recortes | Etiquetados a mano |
|---|---:|---:|---:|---:|
| Mora | 823 | 8 | 11 585 | 2 308 |
| Piña | 768 | 7 | 2 652 | 1 657 |
| Banano | 826 | 40 | 1 420 | 1 420 |
| **Total** | **2 417** | | **15 657** | **5 385** |

Los recortes sin etiqueta manual no se usan para entrenar ni para evaluar.

### Etiquetas

Las etiquetas están en [`etiquetas.csv`](Algorithm/codes/Dataset_codes/data/etiquetas.csv) (columnas `objeto, fruta, clase`):

| Mora | | Piña | | Banano | |
|---|---:|---|---:|---|---:|
| Sana | 2 058 | Sana | 636 | Sano | 851 |
| Antracnosis | 41 | Pudrición | 100 | Trips | 33 |
| Moho gris | 47 | Fusarium | 68 | Phytophthora | 10 |
| | | Daño externo | 29 | | |
| | | Phytophthora | 22 | | |
| | | Corte interno | 6 | | |
| Descartados | 162 | Descartados | 796 | Descartados | 526 |

Criterios de etiquetado:

- **Mora.** Drupas secas, pardas o momificadas → antracnosis. Cubierta gris o blanquecina, polvorienta → moho gris. Moras rojas o verdes inmaduras y «drupa blanca» por sol → sana.
- **Piña.** Pudrición solo con tejido podrido visible, sin importar la madurez. Cortes, grietas y mordidas → daño externo. Fotos de piña cortada por dentro → corte interno, que no se usa para entrenar.
- **Banano.** Se segmenta por racimo; las fotos de bananos sueltos se segmentan por dedo. Clases: sano, trips (plaga) y phytophthora.
- **Todas.** Recortes de solo hojas, corona, tallo o fondo, fragmentos delgados y recortes ilegibles → descartado.

### Base de entrenamiento

Los modelos se entrenan con 3 647 recortes de esa base, llevados a 512 px y agrupados en las clases que predice cada modelo. Las imágenes están en [`Algorithm/data_v4_512/`](Algorithm/data_v4_512/), una carpeta por clase, y la lista, recorte por recorte, en [`dataset_entrenamiento.csv`](Algorithm/codes/Dataset_codes/data/dataset_entrenamiento.csv).

| Fruta | Clases | Recortes |
|---|---|---:|
| Mora | sana 1 944 · antracnosis 31 · moho gris 10 | 1 985 |
| Piña | sana 606 · enferma 197 (pudrición, fusarium, phytophthora y daño externo) | 803 |
| Banano | sano 821 · enfermo 38 (trips y phytophthora) | 859 |

- **Fotos reservadas.** Las fotos de la prueba final (`inferencia/*_test`) no están en la base de entrenamiento.
- **Mora revisada.** Las moras marcadas como enfermas se revisaron de nuevo una por una: las que no mostraban signos claros pasaron a sana o se excluyeron. Por eso hay menos enfermas que en `etiquetas.csv`. Cada cambio, con su motivo, está en [`revision_mora_2026-12-09.csv`](Algorithm/codes/Dataset_codes/data/revision_mora_2026-12-09.csv) y [`revision_mora_2026-12-10.csv`](Algorithm/codes/Dataset_codes/data/revision_mora_2026-12-10.csv).

### Nombres y descarga

- **Fotos:** `<Fruta>_<Mes>_<DD>_<N>`, con la fecha real de captura (por ejemplo `Banan_Jun_10_25.jpg`).
- **Recortes:** `<foto>_<NN>.png` (por ejemplo `Banan_Jun_10_25_00.png`).
- **En este repositorio:** la base de entrenamiento (`Algorithm/data_v4_512/`) y la prueba final (`inferencia/*_test`).
- **En Google Drive:** las fotos originales completas y todos los recortes, en la carpeta [`ORGANIZACION BASE DE DATOS`](https://drive.google.com/drive/folders/1wzLPTt5SAcdei6OD2aFI09X8UzJqQ7CC), con acceso para el equipo del proyecto.

```
ORGANIZACION BASE DE DATOS/
├── 1_fotos_originales/<Fruta>/                fotos completas
├── 2_recortes_segmentados/<Fruta>/<clase>/    recortes según su etiqueta
└── 3_descartes_segmentacion/<Fruta>/          detecciones rechazadas por los filtros
```

## Pipeline

```mermaid
flowchart LR
  A[Fotos en Google Drive] -->|relacion_drive.py<br/>agregar_desde_drive.py| C[Fotos renombradas<br/>Fruta_Mes_DD_N]
  C -->|segmentar.py · SAM 3| D[Recortes por fruto]
  D -->|etiquetado_visual.py| E[(etiquetas.csv)]
  E -->|construir_dataset.py| F[Base de entrenamiento]
  F -->|cv.py| G[Validación cruzada<br/>y pesos]
  G -->|inferencia.py| I[Diagnóstico de un recorte]
```

1. **Incorporación** (`relacion_drive.py`, `agregar_desde_drive.py`): empareja cada foto local con su original de Drive por contenido, y copia lo que falta con el nombre y la fecha real de captura.
2. **Segmentación** (`segmentar.py`, `Deteccion_y_filtrado/`): SAM 3 con prompts de texto por fruta, eliminación de detecciones duplicadas y filtros de forma, tamaño mínimo, oclusión y enfoque.
3. **Etiquetado** (`etiquetado_visual.py`): herramienta de teclado que muestra cada recorte pendiente junto a su foto original. `revision_sesion.py` y `revisar_etiquetas.py` sirven para revisar lo etiquetado.
4. **Base de entrenamiento** (`construir_dataset.py`, `aplicar_revision.py`, `aplicar_revision_v4.py`): agrupa las clases y aplica las revisiones de mora.
5. **Entrenamiento** (`sota_networks/ajuste/cv.py`): validación cruzada y entrenamiento de los pesos.
6. **Inferencia** (`inferencia/inferencia.py`): script autocontenido que clasifica recortes.

## Modelos

| Fruta | Redes | Archivos en `inferencia/pesos/` | Tamaño |
|---|---|---|---:|
| Mora | EfficientNetV2-S y cuatro DINOv2 ViT-B/14 | `mora_efficientnet_v2_s.pth`, `mora_dinov2_vitb14_ft.pth`, `mora_dinov2_vitb14_ft_v3.pth`, `mora_dinov2_vitb14_ft_v3s2.pth`, `mora_dinov2_vitb14_ft_v4s2.pth` | 1,5 GB |
| Banano | EfficientNetV2-S y DINOv2 ViT-B/14 | `banano_efficientnet_v2_s.pth`, `banano_dinov2_vitb14_ft.pth` | 428 MB |
| Piña | ConvNeXt-Tiny | `pina_convnext_tiny.pth` | 111 MB |

- **Punto de partida.** Todas las redes parten de pesos preentrenados (ImageNet-1k en EfficientNetV2-S y ConvNeXt-Tiny; LVD-142M en DINOv2) y se afinan completas.
- **Ensambles.** En mora y banano se promedian las probabilidades de varias redes, porque con tan pocas imágenes enfermas una red sola cambia mucho de una semilla a otra.
- **DINOv2.** La cabeza es una capa lineal sobre el token de clase y la media de los parches. Las cuatro redes de mora comparten arquitectura y difieren en los datos de entrenamiento.
- **Imágenes sintéticas.** No forman parte de la base de datos. Dos de las redes de mora (`_v3s2` y `_v4s2`) las usaron como aumento de las clases enfermas durante el entrenamiento; la evaluación se hace siempre solo con imágenes reales.
- **Piña liviana.** `pina_mobilenet_v3_large.pth` (17 MB) es la alternativa para equipos con poca memoria.

La implementación está en [`sota_networks/models.py`](sota_networks/models.py) y el cargador que usa la inferencia, en [`inferencia/inferencia.py`](inferencia/inferencia.py).

## Resultados

### Validación cruzada

Cinco pliegues **agrupados por foto** (los recortes de una misma foto nunca quedan repartidos entre entrenamiento y evaluación) y tres semillas. Cada recorte se predice una vez con un modelo que no lo vio; la métrica es el **F1 macro** de esas predicciones, que promedia el F1 de cada clase sin pesar por su tamaño.

| Fruta | Recortes | F1 macro |
|---|---:|---:|
| Mora | 1 985 | 0,761 |
| Banano | 859 | 0,841 |
| Piña | 803 | 0,939 |

### Prueba final

Recortes de fotos reservadas que nunca entraron al entrenamiento. Las imágenes y sus etiquetas están en `inferencia/mora_test`, `banano_test` y `pina_test`; las predicciones, en [`resultados/prueba_final/`](resultados/prueba_final/).

| Fruta | Aciertos | Sanas | Enfermas |
|---|---:|---:|---:|
| Mora | 34 de 36 | 33 de 33 | 1 de 3 |
| Banano | 33 de 35 | 30 de 30 | 3 de 5 |
| Piña | 47 de 52 | 29 de 30 | 18 de 22 |

El modelo liviano de piña acierta 50 de 52 en esta prueba. El detalle de todos los resultados está en el [reporte del clasificador](resultados/informes/reporte_clasificador.pdf).

## Limitaciones

- **Pocas imágenes enfermas.** La base de entrenamiento tiene 41 moras, 197 piñas y 38 bananos afectados. En mora, una sola imagen mueve el F1 macro cerca de 0,02.
- **Mora detecta pocas enfermas en fotos nuevas.** En la prueba final acierta 1 de 3. Hacen falta más fotos reales de moras enfermas de plantas distintas, en especial frutos secos o momificados.
- **Prueba final pequeña.** Entre 35 y 52 recortes por fruta; confirma que casi no hay falsas alarmas, pero no alcanza para medir con precisión la detección de enfermedad.
- **Enfermedad sin nombre en piña y banano.** Estos dos modelos dicen si el fruto está sano o enfermo, no cuál es la enfermedad.
- **Costo.** El ensamble de mora pasa cada recorte por cinco redes; se midió en GPU de escritorio, no en un celular.

## Reproducir

**Agregar fotos nuevas a la base de datos.** La segmentación necesita `sam3.pt` (3,4 GB), que Meta distribuye con licencia en `huggingface.co/facebook/sam3`; se descarga con `hf download facebook/sam3 sam3.pt --local-dir Algorithm/codes`.

```bash
python Algorithm/codes/Dataset_codes/relacion_drive.py                   # qué falta
python Algorithm/codes/Dataset_codes/agregar_desde_drive.py              # copiar y renombrar
python Algorithm/codes/Dataset_codes/segmentar.py mora --gpu 0           # SAM 3 (mora | pina | banano)
python Algorithm/codes/Dataset_codes/etiquetado_visual.py --fruta mora   # etiquetar lo pendiente
python Algorithm/codes/Dataset_codes/recuento_pdf.py                     # recuento en PDF
```

Los scripts esperan las fotos en `Algorithm/Our_dataset_sin_segmen/{Moras,Pinas,bananos}` y los recortes en `dataset_segm/{Moras,Pinas,Bananos}`.

**Entrenar un modelo.** `cv.py` lee la base de entrenamiento de `Algorithm/data_v4_512/`, que tiene una subcarpeta por clase.

```bash
cd sota_networks/ajuste
# validación cruzada de una configuración
python cv.py --fruta pina --modelo convnext_tiny --opt adamw --lr 3e-4 --wd 0.05 --data ../../Algorithm/data_v4_512 --nombre R1 --gpu 0
# la misma configuración con todos los datos -> inferencia/pesos/pina_convnext_tiny.pth
python cv.py --fruta pina --modelo convnext_tiny --opt adamw --lr 3e-4 --wd 0.05 --data ../../Algorithm/data_v4_512 --nombre final --final --gpu 0
# calificar un ensamble con las predicciones guardadas
python recalificar.py A2+F2+F2v3S2
```

Las redes DINOv2 se afinan con `--modelo dinov2_vitb14_ft --opt adamw --lr 1e-5 --wd 0.05 --lr_cabeza 100 --epocas 30`. La configuración exacta de cada corrida está en la columna `config` de [`resultados_cv.csv`](sota_networks/ajuste/resultados_cv.csv).

## Estructura del repositorio

```
mercoia/
├── README.md · title.png · requirements.txt
├── Algorithm/data_v4_512/<clase>/       # base de entrenamiento: 3 647 recortes de 512 px (Git LFS)
├── Algorithm/codes/
│   ├── efficenet.py                     # transformaciones, partición por foto, utilidades de entrenamiento
│   └── Dataset_codes/
│       ├── relacion_drive.py            # cruce local ↔ Drive por contenido
│       ├── agregar_desde_drive.py       # copia y renombra las fotos que faltan
│       ├── renombrar_fotos.py           # convención Fruta_Mes_DD_N
│       ├── segmentar.py                 # SAM 3 por fruta
│       ├── Deteccion_y_filtrado/        # prompts y filtros de SAM 3 por fruta
│       ├── etiquetado_visual.py         # herramienta de etiquetado por teclado
│       ├── revision_sesion.py           # láminas numeradas para revisar una sesión de etiquetado
│       ├── revisar_etiquetas.py         # etiquetas dudosas por validación cruzada
│       ├── quitar_duplicados.py         # retira fotos repetidas y sus recortes
│       ├── construir_dataset.py         # etiquetas.csv → base de entrenamiento
│       ├── aplicar_revision*.py         # aplican las revisiones de mora
│       ├── generar_augmentacion.py      # copias aumentadas en disco
│       ├── estado_dataset.py · recuento_pdf.py   # recuento de la base en Excel y en PDF
│       ├── armar_drive.py               # copia organizada por fruta y clase para Google Drive
│       └── data/                        # etiquetas.csv, dataset_entrenamiento.csv, revisiones, relacion_drive.csv
├── sota_networks/
│   ├── models.py                        # arquitecturas
│   ├── train.py                         # utilidades de entrenamiento
│   └── ajuste/
│       ├── cv.py                        # validación cruzada por foto y entrenamiento de los pesos
│       ├── recalificar.py · ensamble.py # calificar ensambles con las predicciones guardadas
│       ├── buscar.py · por_fruta.py · analizar.py · dino_sonda.py · lamina_revision.py
│       └── resultados_cv.csv            # todas las corridas, con su configuración
├── inferencia/
│   ├── inferencia.py                    # script autocontenido
│   ├── pesos/                           # modelos de mora, banano y piña (Git LFS)
│   └── mora_test/ · banano_test/ · pina_test/   # prueba final: recortes de fotos reservadas
└── resultados/
    ├── prueba_final/                    # predicciones de los modelos en la prueba final
    └── informes/reporte_clasificador.pdf
```

## Proyecto y autoría

MercoIA se desarrolla en el proyecto «Plataforma digital inteligente para la soberanía alimentaria y el derecho a la alimentación, basada en la consulta comparativa de precios en mercados mayoristas y la detección temprana de enfermedades en cultivos mediante IA, como herramienta para una producción sostenible y competitiva en asociaciones campesinas de Santander», C.E.C 268-2025, de la convocatoria 962-2024 SENAINNOVA para fomentar acceso y adopción de tecnologías avanzadas en sector agroalimentario.

- **Ejecuta:** MERCORED.
- **Apoya:** Universidad Industrial de Santander y High Dimensional Signal Processing Research Group (HDSP).
- **Financia:** SENA y Minciencias.

Autor del repositorio: Jose Alejandro Barrios Pico.

```bibtex
@misc{mercoia2026,
  title  = {MercoIA: base de datos y modelos para la detección de enfermedades en mora, piña y banano a partir de imágenes RGB},
  author = {Barrios Pico, Jose Alejandro},
  year   = {2026},
  howpublished = {\url{https://github.com/Josebarr20/mercoia}}
}
```

Referencias: Tan y Le (ICML 2021, EfficientNetV2), Liu et al. (CVPR 2022, ConvNeXt), Oquab et al. (TMLR 2024, DINOv2), Howard et al. (ICCV 2019, MobileNetV3). Segmentación con SAM 3 de Meta, vía Ultralytics.
