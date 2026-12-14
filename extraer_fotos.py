import cv2
import os

# Pon aquí el nombre de tu vídeo
nombre_video = 'video_motos3.mp4'
carpeta_salida = 'dataset_campus'

if not os.path.exists(carpeta_salida):
    os.makedirs(carpeta_salida)

cap = cv2.VideoCapture(nombre_video)
fps = int(cap.get(cv2.CAP_PROP_FPS)) # Averiguamos los frames por segundo
contador_frames = 0
contador_fotos = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    # Guardamos 1 foto cada segundo exacto
    if contador_frames % fps == 0:
        nombre_foto = os.path.join(carpeta_salida, f"foto_{contador_fotos:03d}.jpg")
        cv2.imwrite(nombre_foto, frame)
        contador_fotos += 1
        print(f"Guardada: {nombre_foto}")
        
    contador_frames += 1

cap.release()
print("¡Extracción terminada!")
