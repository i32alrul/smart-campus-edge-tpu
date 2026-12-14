import cv2
import math
from pycoral.utils.edgetpu import make_interpreter
from pycoral.utils.dataset import read_label_file
from pycoral.adapters import common, detect

# 1. Cargar el modelo en la TPU
interpreter = make_interpreter('ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite')
interpreter.allocate_tensors()
labels = read_label_file('coco_labels.txt')
model_width, model_height = common.input_size(interpreter)

# 2. Cargar el vídeo
cap = cv2.VideoCapture('video_prueba.mp4') 

# --- TRACKING PROFESIONAL CON MEMORIA ---
vehiculos = {} 
total_vehiculos_detectados = 0

max_desaparecido = 45  
distancia_maxima = 400 

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: 
        print("Fin del vídeo.")
        break
        
    ancho_pantalla = frame.shape[1]
    alto_pantalla = frame.shape[0] 
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, (model_width, model_height))
    
    common.set_input(interpreter, frame_resized)
    interpreter.invoke()
    
    # Sensibilidad al 0.50
    objs = detect.get_objects(interpreter, score_threshold=0.50)
    
    escala_x = ancho_pantalla / model_width
    escala_y = alto_pantalla / model_height

    centros_actuales = []

    for obj in objs:
        # Solo Bicis (1), Coches (2), Motos (3)
        if obj.id in [1, 2, 3]: 
            bbox = obj.bbox.scale(escala_x, escala_y)
            xMin, yMin, xMax, yMax = int(bbox.xmin), int(bbox.ymin), int(bbox.xmax), int(bbox.ymax)
            cx = int((xMin + xMax) / 2)
            cy = int((yMin + yMax) / 2)
            
            # Traducción estricta al español y Class Mapping
            if obj.id == 2:
                nombre_label = "Coche"
            else:
                nombre_label = "Moto" # Agrupa IDs 1 y 3
                
            centros_actuales.append((cx, cy, xMin, yMin, xMax, yMax, nombre_label))

    # --- LÓGICA DE EMPAREJAMIENTO CON ZONA SEGURA INVISIBLE ---
    margen_logico = ancho_pantalla * 0.15 

    if len(vehiculos) == 0:
        for cx, cy, xMin, yMin, xMax, yMax, nombre in centros_actuales:
            if cx > margen_logico and cx < (ancho_pantalla - margen_logico):
                vehiculos[total_vehiculos_detectados] = {"centro": (cx, cy), "desaparecido": 0}
                total_vehiculos_detectados += 1
    else:
        centros_nuevos_indices = list(range(len(centros_actuales)))
        vehiculos_viejos_ids = list(vehiculos.keys())

        for v_id in list(vehiculos.keys()):
            if len(centros_nuevos_indices) == 0: break
            
            cx_ant, cy_ant = vehiculos[v_id]["centro"]
            
            distancias = []
            for i in centros_nuevos_indices:
                cx_nuevo, cy_nuevo, _, _, _, _, _ = centros_actuales[i]
                dist = math.hypot(cx_ant - cx_nuevo, cy_ant - cy_nuevo)
                distancias.append((dist, i))
                
            distancias.sort()
            mejor_dist, mejor_idx = distancias[0]

            if mejor_dist < distancia_maxima:
                cx_nuevo, cy_nuevo, _, _, _, _, _ = centros_actuales[mejor_idx]
                vehiculos[v_id]["centro"] = (cx_nuevo, cy_nuevo)
                vehiculos[v_id]["desaparecido"] = 0
                centros_nuevos_indices.remove(mejor_idx)
                vehiculos_viejos_ids.remove(v_id)

        for v_id in vehiculos_viejos_ids:
            vehiculos[v_id]["desaparecido"] += 1
            if vehiculos[v_id]["desaparecido"] > max_desaparecido:
                del vehiculos[v_id]

        for i in centros_nuevos_indices:
            cx_nuevo, cy_nuevo, _, _, _, _, _ = centros_actuales[i]
            
            if cx_nuevo > margen_logico and cx_nuevo < (ancho_pantalla - margen_logico):
                vehiculos[total_vehiculos_detectados] = {"centro": (cx_nuevo, cy_nuevo), "desaparecido": 0}
                total_vehiculos_detectados += 1

    for cx, cy, xMin, yMin, xMax, yMax, nombre in centros_actuales:
        # Coches en verde, Motos en azul
        color = (0, 255, 0) if nombre == "Coche" else (255, 0, 0)
        
        cv2.rectangle(frame, (xMin, yMin), (xMax, yMax), color, 2)
        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1) 
        cv2.putText(frame, nombre, (xMin, yMin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # --- RECUADRO ESTÉTICO A TODA PANTALLA ---
    cv2.rectangle(frame, (0, 0), (ancho_pantalla, alto_pantalla), (0, 255, 255), 4)

    texto_contador = f"Total Vehiculos: {total_vehiculos_detectados}"
    cv2.putText(frame, texto_contador, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            
    cv2.imshow('Monitorizacion Smart Campus', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
