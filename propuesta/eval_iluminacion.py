# =============================================================================
# ARCHIVO: eval_iluminacion.py
#
# Análisis del problema:
#   Antes de decidir si aplicar realce (gamma, LiteIE, CLAHE, etc.) o pasar el
#   frame tal cual, el sistema necesita una forma rápida y barata de medir qué
#   tan iluminada está la escena. Este script es la prueba aislada de ese
#   primer bloque: lee la cámara, calcula tres estadísticas sobre el canal de
#   luminancia y clasifica el frame en una de tres bandas (BIEN, MODERADA,
#   CRITICA). No aplica ningún realce — solo evalúa y dibuja la decisión en
#   pantalla, de modo que se pueda ajustar visualmente los umbrales antes de
#   conectarlo al pipeline completo.
#   Trabajamos sobre la imagen en escala de grises porque lo que importa para
#   detectar landmarks faciales es la luminancia, no el color. Convertir a
#   gris reduce la varianza y acelera el cálculo a una sola pasada por pixel.
#
# Modelo IPO:
#   Entrada : flujo de video de la cámara web (frames BGR uint8 de OpenCV)
#   Proceso : - por cada frame, convertir a escala de grises
#             - calcular brillo medio, desviación estándar y porcentaje de
#               pixeles oscuros (intensidad < 50)
#             - comparar el brillo medio contra UMBRAL_BAJO y UMBRAL_MEDIO
#               para asignar una clase (BIEN, MODERADA o CRITICA)
#             - dibujar las métricas y la clase sobre el frame con un color
#               que cambia según la severidad (verde / amarillo / rojo)
#   Salida  : ventana en vivo mostrando el frame con los valores y la
#             clasificación, hasta que el usuario presione 'q' o ESC.
# =============================================================================

import cv2
import numpy as np


# -----------------------------------------------------------------------------
# CONSTANTES
#
# Análisis del problema:
#   Los umbrales definen las fronteras entre las tres bandas de iluminación.
#   Están expresados en la escala del canal gris [0, 255]. Los valores
#   iniciales son aproximados y deben ajustarse con pruebas reales: la cámara,
#   la exposición automática y el entorno del conductor afectan dónde conviene
#   poner las fronteras. UMBRAL_BAJO marca el límite a partir del cual la
#   detección facial empieza a fallar y conviene activar LiteIE; UMBRAL_MEDIO
#   marca dónde basta con una corrección ligera (gamma).
# -----------------------------------------------------------------------------
UMBRAL_BAJO = 80     # por debajo de esto -> critica
UMBRAL_MEDIO = 130   # entre BAJO y MEDIO -> moderada


# -----------------------------------------------------------------------------
# FUNCIÓN: evaluar_iluminacion
#
# Análisis del problema:
#   Recibe un frame BGR y devuelve un resumen estadístico de su iluminación
#   junto con la clase a la que pertenece. Usamos tres métricas porque solo la
#   media puede engañarse: una escena con un foco brillante y mucho fondo
#   oscuro puede tener una media razonable y seguir siendo problemática para
#   la detección facial. La desviación estándar y el porcentaje de pixeles
#   oscuros ayudan a diagnosticar esos casos. En esta versión, sin embargo, la
#   decisión de clase usa solo la media — las otras dos se devuelven para
#   mostrarlas en pantalla y poder calibrar a ojo.
#
# Modelo IPO:
#   Entrada : frame — numpy array BGR de forma (H, W, 3), tipo uint8
#   Proceso : - convertir BGR a escala de grises con cv2.cvtColor
#             - calcular media (np.mean) y desviación estándar (np.std)
#             - calcular fracción de pixeles con intensidad < 50 y pasarla a %
#             - comparar la media contra los umbrales para asignar clase
#   Salida  : diccionario con claves
#               "media"      — brillo promedio en [0, 255]
#               "desv"       — desviación estándar de la luminancia
#               "pct_oscuro" — porcentaje de pixeles oscuros (< 50)
#               "clase"      — string: "BIEN", "MODERADA" o "CRITICA"
# -----------------------------------------------------------------------------
def evaluar_iluminacion(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    media = float(np.mean(gray))
    desv = float(np.std(gray))
    pct_oscuro = float(np.mean(gray < 50) * 100.0)

    if media < UMBRAL_BAJO:
        clase = "CRITICA"
    elif media < UMBRAL_MEDIO:
        clase = "MODERADA"
    else:
        clase = "BIEN"

    return {
        "media": media,
        "desv": desv,
        "pct_oscuro": pct_oscuro,
        "clase": clase,
    }


# -----------------------------------------------------------------------------
# BUCLE PRINCIPAL
#
# Análisis del problema:
#   Captura frames de la cámara por defecto, los pasa por evaluar_iluminacion
#   y dibuja el resultado encima del propio frame. El color del texto cambia
#   con la clase para tener una señal visual inmediata sin necesidad de leer
#   los números: verde = bien, amarillo = moderada, rojo = crítica. El bucle
#   sale limpiamente con 'q' o ESC y libera la cámara y las ventanas.
#
# Modelo IPO:
#   Entrada : flujo de cv2.VideoCapture(0)
#   Proceso : - leer frame
#             - llamar a evaluar_iluminacion
#             - elegir color según la clase
#             - dibujar media, desviación, % oscuros y clase con cv2.putText
#             - mostrar el frame con cv2.imshow
#             - esperar tecla; si es 'q' o ESC, salir
#   Salida  : ventana "Evaluacion de iluminacion" actualizada en cada frame
# -----------------------------------------------------------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    info = evaluar_iluminacion(frame)

    color = (0, 255, 0) if info["clase"] == "BIEN" else \
            (0, 255, 255) if info["clase"] == "MODERADA" else (0, 0, 255)

    cv2.putText(frame, f"Brillo medio : {info['media']:.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(frame, f"Desv. std    : {info['desv']:.1f}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(frame, f"% oscuros    : {info['pct_oscuro']:.1f}%", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(frame, f"Clase        : {info['clase']}", (10, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

    cv2.imshow("Evaluacion de iluminacion", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
