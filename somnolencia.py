import cv2
import mediapipe as mp
import math

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def distancia(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def calcular_EAR(puntos):
    A = distancia(puntos[1], puntos[5])
    B = distancia(puntos[2], puntos[4])
    C = distancia(puntos[0], puntos[3])
    return (A + B) / (2.0 * C)

#  PARÁMETROS CLAVE

UMBRAL_EAR = 0.17
FRAMES_CERRADOS = 20  # cuantos frames seguidos para alerta

contador = 0

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
max_num_faces=1,
refine_landmarks=True
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            left_eye_points = []
            right_eye_points = []

            for idx in LEFT_EYE:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)
                left_eye_points.append((x, y))

            for idx in RIGHT_EYE:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)
                right_eye_points.append((x, y))

            ear_izq = calcular_EAR(left_eye_points)
            ear_der = calcular_EAR(right_eye_points)
            ear = (ear_izq + ear_der) / 2.0

            # Mostrar EAR
            cv2.putText(frame, f"EAR: {ear:.2f}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 🔥 LÓGICA DE SOMNOLENCIA
            if ear < UMBRAL_EAR:
                contador += 1
            else:
                contador = 0

            # Si supera el límite → alerta
            if contador >= FRAMES_CERRADOS:
                cv2.putText(frame, "SOMNOLENCIA DETECTADA!", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("Detector de Somnolencia", frame)

    key = cv2.waitKey(1)
    if key == ord('q') or key == 27:
        break


cap.release()
cv2.destroyAllWindows()
