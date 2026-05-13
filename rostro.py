import cv2  # OpenCV
import mediapipe as mp  # Librería de detección

# Inicializamos MediaPipe para detección facial

mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

# Configuración del detector

face_detection = mp_face_detection.FaceDetection(
model_selection=0,  # 0 = cerca, 1 = lejos
min_detection_confidence=0.5  # confianza mínima
)

# Abrimos la cámara

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: No se pudo acceder a la cámara")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error al leer frame")
        break

    # Convertimos la imagen a RGB (MediaPipe usa RGB, no BGR)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Procesamos el frame para detectar rostro
    results = face_detection.process(frame_rgb)

    # Si detecta caras
    if results.detections:
        for detection in results.detections:
            # Dibujamos un cuadro alrededor del rostro
            mp_drawing.draw_detection(frame, detection)

    # Mostramos el resultado
    cv2.imshow("Deteccion de Rostro", frame)

    # Salir con 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# Liberamos recursos

cap.release()
cv2.destroyAllWindows()
