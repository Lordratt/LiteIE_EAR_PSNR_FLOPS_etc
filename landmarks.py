import cv2
import mediapipe as mp

# Inicializamos FaceMesh (detector de puntos faciales)

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
max_num_faces=1,  # Solo una cara
refine_landmarks=True  # Mejora precisión (importante para ojos)
)

# Abrimos la cámara

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: no se pudo abrir la cámara")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
       print("Error al leer frame")
       break

    # Convertimos a RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Procesamos el frame
    results = face_mesh.process(rgb_frame)

    # Si detecta cara
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            
            # Dibujamos TODOS los puntos en la cara
            mp_drawing.draw_landmarks(
                frame,
                face_landmarks,
                mp_face_mesh.FACEMESH_CONTOURS  # Puedes cambiar a TESSELATION si quieres más puntos
            )

    # Mostramos resultado
    cv2.imshow("Landmarks faciales", frame)

    # Salir con 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# Liberamos recursos
cap.release()
cv2.destroyAllWindows()
