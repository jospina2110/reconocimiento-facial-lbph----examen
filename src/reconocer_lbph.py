import cv2
import os

def reconocer_rostros_lbph():
    # Verificar que existe el modelo
    modelo_path = "modeloLBPH.xml"
    if not os.path.exists(modelo_path):
        print(f"❌ No se encontró el modelo en {os.path.abspath(modelo_path)}")
        print("   Entrena el modelo primero ejecutando: python src/entrenar_lbph.py")
        return
    
    # Cargar el modelo entrenado
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(modelo_path)
    
    # Cargar el detector de rostros
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    
    # Diccionario de nombres (debe coincidir con el entrenamiento)
    # Ajusta estos nombres según tus etiquetas
    nombres = {0: 'carlos', 1: 'jorge', 2: 'juan', 3: 'maria'}    
    # Iniciar cámara
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ No se pudo abrir la cámara")
        return
    
    print("✅ Modelo cargado correctamente")
    print("📹 Cámara iniciada - Presiona 'q' para salir")
    print(f"👤 Personas registradas: {list(nombres.values())}")
    print("-" * 50)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convertir a escala de grises
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detectar rostros
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        for (x, y, w, h) in faces:
            # Extraer región del rostro
            roi_gray = gray[y:y+h, x:x+w]
            
            # Predecir
            label, confidence = recognizer.predict(roi_gray)
            
            # Confidence: menor valor = mayor confianza
            # Típicamente < 50 es buena confianza, > 80 es desconocido
            if confidence < 70:
                nombre = nombres.get(label, "Desconocido")
                color = (0, 255, 0)  # Verde
                texto = f"{nombre} ({confidence:.1f})"
            else:
                nombre = "Desconocido"
                color = (0, 0, 255)  # Rojo
                texto = f"Desconocido ({confidence:.1f})"
            
            # Dibujar rectángulo y texto
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, texto, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Mostrar instrucciones
        cv2.putText(frame, "Presiona 'q' para salir", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Mostrar frame
        cv2.imshow('Reconocimiento Facial LBPH', frame)
        
        # Salir con 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Liberar recursos
    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ Programa finalizado")

if __name__ == "__main__":
    reconocer_rostros_lbph()