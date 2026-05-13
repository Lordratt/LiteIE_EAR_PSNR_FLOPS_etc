import cv2  # Importamos la librería OpenCV

# Abrimos la cámara (0 = cámara principal de tu laptop/webcam)
cap = cv2.VideoCapture(0)

# Verificamos si la cámara se abrió correctamente
if not cap.isOpened():
    print("Error: No se pudo acceder a la cámara")
    exit()

while True:
    # Leemos un frame (imagen) de la cámara
    ret, frame = cap.read()

    # Si no se pudo leer el frame, salimos
    if not ret:
        print("Error: No se pudo recibir el frame")
        break

    # Mostramos el frame en una ventana
    cv2.imshow("Camara en vivo", frame)

    # Espera 1 milisegundo y revisa si presionaste una tecla
    # Si presionas 'q', se cierra el programa
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Liberamos la cámara (muy importante)
cap.release()

# Cerramos todas las ventanas
