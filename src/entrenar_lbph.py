import os
import cv2
import numpy as np

def obtener_imagenes_etiquetas(data_path="DATA/Rostros_reconocidos"):
    # 🔍 DIAGNÓSTICO
    print(f"🔍 Buscando en: {os.path.abspath(data_path)}")
    print(f"📁 ¿Existe? {os.path.exists(data_path)}")
    
    if os.path.exists(data_path):
        print(f"📂 Contenido:")
        for item in os.listdir(data_path):
            item_path = os.path.join(data_path, item)
            if os.path.isdir(item_path):
                archivos = [f for f in os.listdir(item_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                print(f"   └─ {item}/ ({len(archivos)} imágenes)")
    print("─" * 50)
    # FIN DIAGNÓSTICO
    
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    rostros = []
    etiquetas = []
    label_id = 0
    nombres = {}

    for root, dirs, files in os.walk(data_path):
        if root == data_path:
            continue
        nombre_persona = os.path.basename(root)
        nombres[label_id] = nombre_persona

        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                ruta = os.path.join(root, file)
                imagen = cv2.imread(ruta, cv2.IMREAD_GRAYSCALE)
                rostros_detectados = detector.detectMultiScale(imagen, scaleFactor=1.1, minNeighbors=5)

                for (x, y, w, h) in rostros_detectados:
                    roi = imagen[y:y+h, x:x+w]
                    rostros.append(roi)
                    etiquetas.append(label_id)
        label_id += 1

    return rostros, np.array(etiquetas), nombres

# Entrenar
rostros, etiquetas, nombres = obtener_imagenes_etiquetas()

if len(rostros) == 0:
    print("❌ No se encontraron imágenes para entrenar.")
else:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(rostros, etiquetas)
    recognizer.save("modeloLBPH.xml")
    print(f"✅ Modelo guardado. Etiquetas: {nombres}")