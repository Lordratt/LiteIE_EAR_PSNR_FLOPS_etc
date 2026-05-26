# =============================================================================
# ARCHIVO: sistema_adaptativo.py
#
# Análisis del problema:
#   Este script es el primer intento integrado de la propuesta del trabajo:
#   un sistema de detección de somnolencia que decide dinámicamente cuánto
#   esfuerzo invertir en mejorar la imagen antes de analizar el rostro. La
#   idea central es que NO todos los frames necesitan el mismo procesamiento.
#   Aplicar LiteIE en todos los frames sería caro y, cuando la luz ya es
#   buena, totalmente innecesario; aplicar solo gamma sería barato pero en
#   condiciones críticas (escena casi negra) no recupera suficiente detalle
#   para que MediaPipe encuentre los landmarks. La solución es jerárquica:
#     - BIEN     -> el frame se usa tal cual, sin ningún realce.
#     - MODERADA -> corrección gamma adaptativa (barata, rápida).
#     - CRITICA  -> LiteIE (más costoso pero recupera detalle en luz muy baja).
#   Después del realce el flujo es siempre el mismo: detectar landmarks con
#   FaceMesh, calcular EAR sobre los ojos, suavizar con media móvil, contar
#   frames consecutivos con EAR bajo y, si supera el umbral, mostrar alerta
#   de somnolencia. Esta organización mantiene la tasa de FPS alta en
#   condiciones normales y solo paga el costo de LiteIE cuando realmente vale
#   la pena.
#
# Modelo IPO:
#   Entrada : flujo de la cámara web + pesos entrenados de LiteIE en
#             snapshots/epoth_199.pth
#   Proceso : - cargar LiteIE una sola vez al inicio (GPU si hay, CPU si no)
#             - hacer warmup con el primer frame
#             - por cada frame:
#                 * clasificar la iluminación con clasificar_iluminacion
#                 * aplicar realce condicional: pass-through / gamma / LiteIE
#                 * correr MediaPipe FaceMesh sobre el frame realzado
#                 * extraer puntos de ambos ojos y calcular EAR promedio
#                 * suavizar con media móvil de 5 frames
#                 * incrementar contador de frames cerrados si EAR < umbral,
#                   reiniciarlo si no
#                 * si contador >= FRAMES_CERRADOS, dibujar alerta
#                 * dibujar overlay con clase de luz, brillo y gamma usado
#             - salir limpiamente con 'q' o ESC
#   Salida  : ventana en vivo con el frame procesado, métricas y alerta
# =============================================================================

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import math
import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp

import model


# -----------------------------------------------------------------------------
# CONSTANTES
#
# Análisis del problema:
#   MODEL_PATH apunta a los pesos entrenados de LiteIE. Los umbrales de
#   iluminación (UMBRAL_BAJO, UMBRAL_MEDIO) deciden la rama del switch y por
#   lo tanto definen el costo computacional promedio del sistema: bajarlos
#   hace que LiteIE se active menos pero tolera condiciones más oscuras antes
#   de actuar. GAMMA_MIN y GAMMA_MAX acotan el rango de aclarado. Las listas
#   LEFT_EYE / RIGHT_EYE son los índices de FaceMesh para los seis puntos
#   estándar de cada ojo en el cálculo de EAR. UMBRAL_EAR y FRAMES_CERRADOS
#   son los parámetros del clasificador de somnolencia: el primero define
#   "ojo cerrado" y el segundo cuántos frames consecutivos tienen que estar
#   por debajo para disparar la alerta.
# -----------------------------------------------------------------------------
MODEL_PATH = "snapshots/epoth_199.pth"

UMBRAL_BAJO = 80
UMBRAL_MEDIO = 130

GAMMA_MIN = 0.4
GAMMA_MAX = 1.0

LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

UMBRAL_EAR = 0.18
FRAMES_CERRADOS = 20


# -----------------------------------------------------------------------------
# CARGA DE LiteIE (una sola vez)
#
# Análisis del problema:
#   Cargar la red y subir sus pesos al dispositivo cuesta decenas de
#   milisegundos. Hacerlo dentro del bucle haría imposible llegar a tiempo
#   real. Aquí lo cargamos a nivel de módulo: cada frame solo paga la pasada
#   forward, que es muy barata gracias al tamaño minúsculo del modelo (58
#   parámetros). map_location asegura que los pesos se carguen al device
#   correcto aunque hayan sido entrenados en otro tipo de hardware. eval()
#   desactiva comportamientos de entrenamiento (dropout / batchnorm).
#
# Modelo IPO:
#   Entrada : MODEL_PATH (archivo con los pesos entrenados)
#   Proceso : - elegir device: CUDA si está disponible, si no CPU
#             - instanciar LiteIE y moverlo a ese device
#             - cargar el state_dict con map_location=device
#             - poner el modelo en modo eval
#   Salida  : objeto 'litie' listo para inferencia en el device elegido
# -----------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
litie = model.LiteIE().to(device)
litie.load_state_dict(torch.load(MODEL_PATH, map_location=device))
litie.eval()
print(f"LiteIE cargado en {device}")


# -----------------------------------------------------------------------------
# FUNCIÓN: clasificar_iluminacion
#
# Análisis del problema:
#   Versión simplificada del clasificador de eval_iluminacion.py: solo
#   devuelve la clase y la media, que son los dos datos que el bucle
#   principal realmente necesita para tomar decisiones y mostrar overlay.
#   La desviación estándar y el porcentaje de oscuros se omiten porque
#   añadirían cálculo sin afectar la decisión en esta versión.
#
# Modelo IPO:
#   Entrada : frame — numpy array BGR uint8 de forma (H, W, 3)
#   Proceso : - convertir BGR a gris con cv2.cvtColor
#             - calcular la media con np.mean
#             - comparar con UMBRAL_BAJO y UMBRAL_MEDIO para decidir clase
#   Salida  : tupla (clase, media)
#               clase — string: "CRITICA", "MODERADA" o "BIEN"
#               media — float en [0, 255], brillo promedio del frame
# -----------------------------------------------------------------------------
def clasificar_iluminacion(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    media = float(np.mean(gray))
    if media < UMBRAL_BAJO:
        return "CRITICA", media
    if media < UMBRAL_MEDIO:
        return "MODERADA", media
    return "BIEN", media


# -----------------------------------------------------------------------------
# FUNCIÓN: gamma_adaptativo
#
# Análisis del problema:
#   Mismo mapeo lineal que en mejora_gamma.py: brillo 0 → GAMMA_MIN (aclarado
#   fuerte), brillo 128 o más → GAMMA_MAX = 1.0 (sin cambio). Se duplica aquí
#   a propósito para que el script sea standalone y se pueda ajustar sin
#   tocar otros archivos.
#
# Modelo IPO:
#   Entrada : brillo_medio — float en [0, 255]
#   Proceso : - normalizar a t = clip(brillo_medio / 128, 0, 1)
#             - lerp lineal: gamma = GAMMA_MIN + (GAMMA_MAX - GAMMA_MIN) * t
#   Salida  : float — valor de gamma a aplicar
# -----------------------------------------------------------------------------
def gamma_adaptativo(brillo_medio):
    t = np.clip(brillo_medio / 128.0, 0.0, 1.0)
    return GAMMA_MIN + (GAMMA_MAX - GAMMA_MIN) * t


# -----------------------------------------------------------------------------
# FUNCIÓN: aplicar_gamma
#
# Análisis del problema:
#   Aplica la corrección gamma con la técnica estándar de tabla LUT: en lugar
#   de calcular pow() por pixel, se precalculan los 256 valores posibles una
#   sola vez y luego cv2.LUT mapea cada pixel del frame en una sola pasada
#   vectorizada en C. El costo es despreciable comparado con cualquier paso
#   de visión por computadora.
#
# Modelo IPO:
#   Entrada : frame — numpy array BGR uint8 de forma (H, W, 3)
#             gamma — float positivo (< 1 aclara, > 1 oscurece)
#   Proceso : - construir tabla[i] = ((i/255) ** gamma) * 255 para i en 0..255
#             - aplicar cv2.LUT(frame, tabla)
#   Salida  : numpy array BGR uint8 de la misma forma, corregido
# -----------------------------------------------------------------------------
def aplicar_gamma(frame, gamma):
    # out = in^gamma directo (NO 1/gamma). Ej. con gamma=0.4 y pixel 0.2:
    #   0.2 ** 0.4 ~= 0.525  -> aclara
    tabla = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(frame, tabla)


# -----------------------------------------------------------------------------
# FUNCIÓN: aplicar_liteie
#
# Análisis del problema:
#   LiteIE no acepta un frame de OpenCV directamente: la red trabaja con
#   tensores float32 RGB normalizados a [0, 1] de forma (1, 3, H, W), y sus
#   capas convolucionales requieren que H y W sean múltiplos de 16. Esta
#   función orquesta la conversión completa en ambos sentidos. La inferencia
#   se envuelve en torch.inference_mode() para evitar el coste de guardar
#   gradientes (no estamos entrenando). Si tuvimos que redimensionar el
#   frame, lo volvemos a la resolución original con interpolación bilineal
#   para no perder información al mostrarlo.
#
# Modelo IPO:
#   Entrada : frame — numpy array BGR uint8 de forma (H, W, 3)
#   Proceso : - guardar H, W originales
#             - calcular rw, rh redondeando a múltiplo de 16 (mínimo 16)
#             - BGR → RGB, resize a (rw, rh), normalizar a float32 / 255
#             - permutar a (1, 3, rh, rw) y mover al device
#             - pasada forward por LiteIE bajo inference_mode
#             - si fue necesario, interpolar de vuelta a (H, W)
#             - clamp a [0, 1], pasar a CPU, escalar a uint8, RGB → BGR
#   Salida  : numpy array BGR uint8 con el frame mejorado, misma forma
# -----------------------------------------------------------------------------
def aplicar_liteie(frame):
    h, w = frame.shape[:2]
    rw = max(16, (w // 16) * 16)
    rh = max(16, (h // 16) * 16)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (rw, rh))
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(device, non_blocking=True)

    with torch.inference_mode():
        enhanced = litie(tensor)

    if (rw, rh) != (w, h):
        enhanced = F.interpolate(enhanced, size=(h, w), mode="bilinear", align_corners=False)

    out = enhanced.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    out = (out * 255.0).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


# -----------------------------------------------------------------------------
# FUNCIÓN: distancia
#
# Análisis del problema:
#   Calcula la distancia euclidiana entre dos puntos 2D. Se usa como
#   primitiva del cálculo de EAR, que compara distancias verticales contra
#   horizontales entre landmarks específicos de los ojos.
#
# Modelo IPO:
#   Entrada : p1, p2 — tuplas (x, y) en coordenadas de pixel
#   Proceso : - aplicar la fórmula de Pitágoras con math.hypot
#   Salida  : float — distancia entre los dos puntos, en pixeles
# -----------------------------------------------------------------------------
def distancia(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


# -----------------------------------------------------------------------------
# FUNCIÓN: calcular_EAR
#
# Análisis del problema:
#   Calcula el Eye Aspect Ratio: un número que cae bruscamente cuando el ojo
#   se cierra. Es el cociente entre el promedio de dos distancias verticales
#   del ojo y la distancia horizontal. Con el ojo abierto, las verticales son
#   grandes respecto a la horizontal y EAR es alto; al cerrarse, las
#   verticales colapsan y EAR cae cerca de cero. Es la base de la detección
#   de parpadeo y somnolencia.
#
# Modelo IPO:
#   Entrada : puntos — lista de 6 tuplas (x, y) en el orden estándar:
#               [0] = esquina externa, [3] = esquina interna (horizontal)
#               [1], [5] y [2], [4] = pares párpado superior/inferior
#   Proceso : - medir distancias verticales A y B
#             - medir distancia horizontal C
#             - calcular (A + B) / (2.0 * C)
#   Salida  : float — valor EAR (≈ 0.0 cerrado, ≈ 0.25+ abierto)
# -----------------------------------------------------------------------------
def calcular_EAR(puntos):
    A = distancia(puntos[1], puntos[5])
    B = distancia(puntos[2], puntos[4])
    C = distancia(puntos[0], puntos[3])
    return (A + B) / (2.0 * C)


# -----------------------------------------------------------------------------
# BUCLE PRINCIPAL
#
# Análisis del problema:
#   El corazón del sistema. Captura un frame, decide el realce según la
#   clase de iluminación, corre FaceMesh sobre la imagen realzada y calcula
#   el EAR. Para evitar falsos positivos por jitter de un solo frame, se
#   suaviza el EAR con una media móvil de 5 muestras. Un contador cuenta
#   frames consecutivos con EAR por debajo del umbral; al cruzar
#   FRAMES_CERRADOS se dispara la alerta. El overlay siempre muestra la
#   clase de luz, la media y, cuando aplica, el gamma utilizado, lo que
#   sirve para depurar visualmente las decisiones del sistema. Hacemos un
#   warmup con el primer frame para que la primera inferencia real no
#   tarde de más.
#
# Modelo IPO:
#   Entrada : flujo de cv2.VideoCapture(0)
#   Proceso : - configurar FaceMesh (una sola cara, landmarks refinados)
#             - warmup: leer primer frame y llamar a aplicar_liteie
#             - bucle:
#                 * leer frame
#                 * clasificar iluminación → (clase, brillo)
#                 * según clase: dejar igual / gamma / LiteIE
#                 * FaceMesh sobre el frame procesado
#                 * por cada cara: armar puntos de ojos, calcular EAR
#                 * suavizar EAR con historial de 5 frames
#                 * actualizar contador y dibujar alerta si corresponde
#                 * dibujar overlay con clase, brillo y gamma usado
#                 * cv2.imshow y esperar tecla; 'q' o ESC para salir
#             - liberar cámara y cerrar ventanas
#   Salida  : ventana "Sistema adaptativo" con el frame procesado y overlays
# -----------------------------------------------------------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

cap = cv2.VideoCapture(0)

# Warmup para que el primer frame con LiteIE no tarde de mas.
ret, first = cap.read()
if ret:
    _ = aplicar_liteie(first)

contador = 0
historial_ear = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    clase, brillo = clasificar_iluminacion(frame)

    if clase == "BIEN":
        proc = frame
        gamma_usado = None
    elif clase == "MODERADA":
        gamma_usado = gamma_adaptativo(brillo)
        proc = aplicar_gamma(frame, gamma_usado)
    else:  # CRITICA
        proc = aplicar_liteie(frame)
        gamma_usado = None

    # --- FaceMesh + EAR sobre el frame procesado ---
    h, w, _ = proc.shape
    rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            left = []
            right = []
            for idx in LEFT_EYE:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)
                left.append((x, y))
            for idx in RIGHT_EYE:
                x = int(face_landmarks.landmark[idx].x * w)
                y = int(face_landmarks.landmark[idx].y * h)
                right.append((x, y))

            ear_actual = (calcular_EAR(left) + calcular_EAR(right)) / 2.0
            historial_ear.append(ear_actual)
            if len(historial_ear) > 5:
                historial_ear.pop(0)
            ear = sum(historial_ear) / len(historial_ear)

            cv2.putText(proc, f"EAR: {ear:.2f}", (30, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            if ear < UMBRAL_EAR:
                contador += 1
            else:
                contador = 0

            if contador >= FRAMES_CERRADOS:
                cv2.putText(proc, "SOMNOLENCIA DETECTADA!", (30, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

    # --- Overlay de estado del sistema adaptativo ---
    color = (0, 255, 0) if clase == "BIEN" else \
            (0, 255, 255) if clase == "MODERADA" else (0, 0, 255)
    etiqueta = f"Luz: {clase} (brillo {brillo:.0f})"
    if gamma_usado is not None:
        etiqueta += f"  gamma={gamma_usado:.2f}"
    cv2.putText(proc, etiqueta, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("Sistema adaptativo", proc)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
