# Implementación de Edge TPU para monitorización en un Smart Campus

Trabajo de Arquitecturas Paralelas: detección y conteo de vehículos en un campus universitario a partir de vídeo, procesando los fotogramas en local con un Google Coral USB Accelerator (Edge TPU), sin enviar el vídeo por la red.

## Cómo funciona

- Modelo SSD MobileNet v2 (COCO) cuantizado y compilado para Edge TPU.
- Se filtran las clases de vehículos y se sigue cada uno entre fotogramas por la distancia entre centros, para no contarlo dos veces.
- Los vehículos nuevos solo se cuentan fuera de los márgenes laterales (15 % a cada lado).

## Requisitos

- Google Coral USB Accelerator con su *runtime*
- Python con `pycoral` y OpenCV (`cv2`)
- En la misma carpeta (no incluidos en el repositorio):
  - `ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite`
  - `video_prueba.mp4`

## Ejecución

```
python detector.py
```

Pulsa `q` para salir.

## Extracción de imágenes

`extraer_fotos.py` guarda un fotograma por segundo de un vídeo en `dataset_campus/`.

## Nota sobre el entrenamiento

Se intentó reducir la confusión entre patinetes y bicicletas reentrenando la red con *transfer learning*, pero `tflite-model-maker` está obsoleta y no es compatible con los entornos actuales. Se resolvió por programación, reasignando las clases (*class mapping*).
