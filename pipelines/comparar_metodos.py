# =============================================================================
# ARCHIVO: comparar_metodos.py
#
# Análisis del problema:
#   Banco de pruebas en video para comparar los métodos de realce disponibles
#   en el proyecto. Muestra dos paneles lado a lado: a la izquierda el frame
#   "mejorado" por el método elegido, a la derecha el frame original. Sobre el
#   panel mejorado se dibujan métricas en tiempo real (FPS, brillo, PSNR,
#   SSIM, EAR, MAR), sobre el panel original solo EAR y MAR. Sirve para
#   apreciar visualmente y cuantitativamente el efecto de cada método.
#
#   Métodos seleccionables (parámetro --metodo):
#     gamma       -> propuesta/mejora_gamma.py
#     adaptativo  -> propuesta/sistema_adaptativo.py
#     liteie      -> pipelines/mejora_luz_video.py
#
#   Notas sobre las métricas:
#     - PSNR y SSIM se calculan entre el frame mejorado y el original. No
#       existe ground truth en video, así que NO miden calidad absoluta sino
#       "cuánto se alejó el realce de la imagen original". Útil para comparar
#       métodos: cuanto más bajo PSNR / más bajo SSIM, más agresivo es el
#       realce respecto al original.
#     - Brillo: media del canal gris del frame mejorado, en [0, 255].
#     - EAR: Eye Aspect Ratio, promedio de ambos ojos.
#     - MAR: Mouth Aspect Ratio, análogo al EAR sobre 6 puntos de la boca.
#     - FPS: promedio móvil del rendimiento real del bucle completo
#       (lectura + realce + métricas + draw), no del fps del video.
#
# Modelo IPO:
#   Entrada : video (data/vid1eval.mp4 por defecto) + nombre de método
#   Proceso : - cargar LiteIE una sola vez
#             - leer frame, redimensionar a DISPLAY_WIDTH
#             - aplicar el método de realce elegido
#             - calcular métricas sobre el mejorado y EAR/MAR en ambos
#             - componer panel mejorado | panel original con overlays
#             - mostrar y avanzar al siguiente frame
#   Salida  : ventana con el comparativo, hasta 'q' o ESC
#
# Uso:
#   .venv\Scripts\python.exe pipelines\comparar_metodos.py --video data\vid1eval.mp4 --metodo adaptativo
#   .venv\Scripts\python.exe pipelines\comparar_metodos.py --video data\vid2eval.mp4 --metodo liteie
# =============================================================================

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import math
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp

import model
from utils.enhancement import aplicar_clahe


# -----------------------------------------------------------------------------
# CONSTANTES
# -----------------------------------------------------------------------------
MODEL_PATH = "snapshots/epoth_199.pth"
DISPLAY_WIDTH = 640   # ancho de cada panel al mostrar/procesar

# Indices MediaPipe FaceMesh
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
# 6 puntos de la boca dispuestos como EAR:
#   [0]=esq. derecha, [3]=esq. izquierda  (horizontal)
#   [1],[5]=par labio sup/inf cerca de [0] (vertical 1)
#   [2],[4]=par labio sup/inf cerca de [3] (vertical 2)
MOUTH = [61, 39, 269, 291, 405, 181]

# Bandas y rango de gamma (consistentes con propuesta/sistema_adaptativo.py)
UMBRAL_BAJO = 80
UMBRAL_MEDIO = 130
GAMMA_MIN = 0.4
GAMMA_MAX = 1.0


# -----------------------------------------------------------------------------
# CARGA DE LiteIE (una sola vez)
# -----------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
litie = model.LiteIE().to(device)
litie.load_state_dict(torch.load(MODEL_PATH, map_location=device))
litie.eval()


# -----------------------------------------------------------------------------
# BLOQUES DE MEJORA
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


def gamma_adaptativo(brillo):
    t = np.clip(brillo / 128.0, 0.0, 1.0)
    return GAMMA_MIN + (GAMMA_MAX - GAMMA_MIN) * t


def aplicar_gamma(frame, gamma):
    # out = in^gamma. Con gamma < 1 aclara, con gamma > 1 oscurece.
    tabla = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(frame, tabla)


def metodo_gamma(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brillo = float(np.mean(gray))
    return aplicar_gamma(frame, gamma_adaptativo(brillo)), None


def metodo_adaptativo(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brillo = float(np.mean(gray))
    if brillo < UMBRAL_BAJO:
        return aplicar_liteie(frame), "CRITICA"
    if brillo < UMBRAL_MEDIO:
        g = gamma_adaptativo(brillo)
        return aplicar_gamma(frame, g), f"MODERADA (g={g:.2f})"
    return frame, "BIEN (sin realce)"


def metodo_liteie(frame):
    return aplicar_liteie(frame), None


def metodo_clahe(frame):
    return aplicar_clahe(frame), None


METODOS = {
    "gamma": {
        "nombre": "Gamma adaptativa",
        "archivo": "propuesta/mejora_gamma.py",
        "fn": metodo_gamma,
    },
    "adaptativo": {
        "nombre": "Sistema adaptativo",
        "archivo": "propuesta/sistema_adaptativo.py",
        "fn": metodo_adaptativo,
    },
    "liteie": {
        "nombre": "LiteIE (siempre activo)",
        "archivo": "pipelines/mejora_luz_video.py",
        "fn": metodo_liteie,
    },
    "clahe": {
        "nombre": "CLAHE (LAB)",
        "archivo": "utils/enhancement.py",
        "fn": metodo_clahe,
    },
}


# -----------------------------------------------------------------------------
# EAR / MAR
# -----------------------------------------------------------------------------
def dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def calcular_EAR(p):
    return (dist(p[1], p[5]) + dist(p[2], p[4])) / (2.0 * dist(p[0], p[3]))


def calcular_MAR(p):
    # Misma estructura que EAR: dos verticales sobre una horizontal.
    return (dist(p[1], p[5]) + dist(p[2], p[4])) / (2.0 * dist(p[0], p[3]))


def extraer_puntos(face_landmarks, indices, w, h):
    return [(int(face_landmarks.landmark[i].x * w),
             int(face_landmarks.landmark[i].y * h)) for i in indices]


def ear_mar_de(frame, face_mesh):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    if not results.multi_face_landmarks:
        return None, None
    fl = results.multi_face_landmarks[0]
    left  = extraer_puntos(fl, LEFT_EYE,  w, h)
    right = extraer_puntos(fl, RIGHT_EYE, w, h)
    mouth = extraer_puntos(fl, MOUTH,     w, h)
    ear = (calcular_EAR(left) + calcular_EAR(right)) / 2.0
    mar = calcular_MAR(mouth)
    return ear, mar


# -----------------------------------------------------------------------------
# PSNR / SSIM (mejorado vs original)
# -----------------------------------------------------------------------------
def calcular_psnr(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse < 1e-10:
        return float('inf')
    return 10.0 * math.log10(255.0 ** 2 / mse)


def _ssim_canal(im1, im2):
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    kernel = cv2.getGaussianKernel(11, 1.5)
    win = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(im1, -1, win)[5:-5, 5:-5]
    mu2 = cv2.filter2D(im2, -1, win)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(im1 ** 2, -1, win)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(im2 ** 2, -1, win)[5:-5, 5:-5] - mu2_sq
    sigma12   = cv2.filter2D(im1 * im2, -1, win)[5:-5, 5:-5] - mu1mu2
    num = (2 * mu1mu2 + c1) * (2 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return (num / den).mean()


def calcular_ssim(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.ndim == 3:
        return float(np.mean([_ssim_canal(a[:, :, c], b[:, :, c]) for c in range(3)]))
    return float(_ssim_canal(a, b))


# -----------------------------------------------------------------------------
# ROI (region de ojos + boca)
#
# En vez de procesar el frame entero, ubicamos la cara con FaceMesh y aplicamos
# realce + denoise solo al rectangulo que cubre ambos ojos y la boca. Beneficios:
#   - mucho mas rapido (procesamos < 10% del frame)
#   - no se amplifican macrobloques de zonas que no nos importan
#   - la pegada usa un alpha-blend con bordes difuminados (feather) para no
#     dejar costuras visibles
# Si FaceMesh no encuentra cara en el frame oscuro, se reintenta con una
# version CLAHE como fallback antes de rendirse y procesar el frame completo.
# -----------------------------------------------------------------------------
def _detectar_landmarks(frame, face_mesh):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    r = face_mesh.process(rgb)
    if r.multi_face_landmarks:
        return r.multi_face_landmarks[0]
    # Fallback con CLAHE para frames muy oscuros
    rgb2 = cv2.cvtColor(aplicar_clahe(frame), cv2.COLOR_BGR2RGB)
    r2 = face_mesh.process(rgb2)
    if r2.multi_face_landmarks:
        return r2.multi_face_landmarks[0]
    return None


def calcular_roi(landmarks, w, h, padding=0.30):
    # Cubrimos ojos + boca; el padding agrega margen para no cortar al ras.
    idx = LEFT_EYE + RIGHT_EYE + MOUTH
    xs = [landmarks.landmark[i].x * w for i in idx]
    ys = [landmarks.landmark[i].y * h for i in idx]
    bw = max(xs) - min(xs)
    bh = max(ys) - min(ys)
    x1 = max(0, int(min(xs) - bw * padding))
    y1 = max(0, int(min(ys) - bh * padding))
    x2 = min(w, int(max(xs) + bw * padding))
    y2 = min(h, int(max(ys) + bh * padding))
    if (x2 - x1) < 32 or (y2 - y1) < 32:
        return None  # demasiado chico, mejor procesar frame completo
    return (x1, y1, x2, y2)


def pegar_feather(base, patch, x1, y1, feather=12):
    ph, pw = patch.shape[:2]
    f = min(feather, ph // 4, pw // 4)
    mask = np.zeros((ph, pw), dtype=np.float32)
    if f > 0:
        mask[f:ph - f, f:pw - f] = 1.0
        mask = cv2.GaussianBlur(mask, (0, 0), f / 2.0)
    else:
        mask[:] = 1.0
    mask3 = np.dstack([mask, mask, mask])
    out = base.copy()
    region = out[y1:y1 + ph, x1:x1 + pw].astype(np.float32)
    p = patch.astype(np.float32)
    blended = region * (1.0 - mask3) + p * mask3
    out[y1:y1 + ph, x1:x1 + pw] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


# -----------------------------------------------------------------------------
# DENOISING (post-realce)
#
# Para combatir los macrobloques de compresion del video que se hacen visibles
# cuando el realce amplifica zonas oscuras.
#   bilateral  -> rapido, preserva bordes; bueno para ruido moderado.
#   nlm        -> lento pero mata mejor los macrobloques (Non-Local Means).
#   media      -> blur gaussiano simple (mas suave, pierde detalle).
#   none       -> sin denoise.
# -----------------------------------------------------------------------------
def aplicar_denoise(frame, modo):
    if modo == "bilateral":
        return cv2.bilateralFilter(frame, d=7, sigmaColor=60, sigmaSpace=60)
    if modo == "nlm":
        return cv2.fastNlMeansDenoisingColored(frame, None, 10, 10, 7, 21)
    if modo == "media":
        return cv2.GaussianBlur(frame, (5, 5), 0)
    return frame  # "none"


# -----------------------------------------------------------------------------
# OVERLAY
# -----------------------------------------------------------------------------
def texto(img, txt, pos, color=(0, 255, 0), scale=0.5, thick=1):
    cv2.putText(img, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Compara metodos de realce sobre video.")
    parser.add_argument("--video", default="data/vid1eval.mp4",
                        help="Ruta al video (por defecto data/vid1eval.mp4)")
    parser.add_argument("--metodo", choices=list(METODOS.keys()), default="adaptativo",
                        help="Metodo de realce a usar")
    parser.add_argument("--denoise", choices=["none", "bilateral", "nlm", "media"],
                        default="bilateral",
                        help="Filtro de denoise aplicado al frame mejorado")
    parser.add_argument("--predenoise", choices=["none", "bilateral", "nlm", "media"],
                        default="none",
                        help="Filtro de denoise aplicado al frame ANTES del realce")
    parser.add_argument("--roi", choices=["yes", "no"], default="yes",
                        help="yes = realzar solo region de ojos+boca; "
                             "no = procesar frame completo (default: yes)")
    args = parser.parse_args()

    info = METODOS[args.metodo]
    fn_mejora = info["fn"]
    nombre = info["nombre"]
    archivo = info["archivo"]

    print(f"Video : {args.video}")
    print(f"Metodo: {nombre} ({archivo})")
    print(f"Device: {device}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"ERROR: no se pudo abrir {args.video}")
        return

    fm_orig = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
    fm_proc = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

    # Warmup con el primer frame para que la primera medicion no este sesgada
    ret, first = cap.read()
    if ret:
        _ = fn_mejora(first)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    hist_fps = []

    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break

        # Resize uniforme para procesar y mostrar.
        h, w = frame.shape[:2]
        new_w = DISPLAY_WIDTH
        new_h = int(h * new_w / w)
        frame = cv2.resize(frame, (new_w, new_h))

        # --- Realce: ROI (ojos+boca) o frame completo ---
        roi_rect = None
        roi_usado = False
        if args.roi == "yes":
            fl_roi = _detectar_landmarks(frame, fm_orig)
            if fl_roi is not None:
                roi_rect = calcular_roi(fl_roi, frame.shape[1], frame.shape[0])

        if roi_rect is not None:
            # Procesar SOLO el ROI
            x1, y1, x2, y2 = roi_rect
            crop = frame[y1:y2, x1:x2].copy()
            if args.predenoise != "none":
                crop = aplicar_denoise(crop, args.predenoise)
            crop_m, extra = fn_mejora(crop)
            if args.denoise != "none":
                crop_m = aplicar_denoise(crop_m, args.denoise)
            mejorado = pegar_feather(frame, crop_m, x1, y1, feather=12)
            roi_usado = True
        else:
            # Frame completo (fallback o --roi no)
            entrada = frame if args.predenoise == "none" else aplicar_denoise(frame, args.predenoise)
            mejorado, extra = fn_mejora(entrada)
            if args.denoise != "none":
                mejorado = aplicar_denoise(mejorado, args.denoise)

        # --- Metricas sobre la region relevante ---
        # Si hay ROI: las metricas se calculan SOLO dentro del recuadro.
        # Si no: sobre el frame completo (como antes).
        if roi_usado:
            x1, y1, x2, y2 = roi_rect
            region_proc = mejorado[y1:y2, x1:x2]
            region_orig = frame[y1:y2, x1:x2]
        else:
            region_proc = mejorado
            region_orig = frame

        gray_proc = cv2.cvtColor(region_proc, cv2.COLOR_BGR2GRAY)
        gray_orig = cv2.cvtColor(region_orig, cv2.COLOR_BGR2GRAY)
        brillo      = float(np.mean(gray_proc))
        brillo_orig = float(np.mean(gray_orig))
        psnr = calcular_psnr(region_proc, region_orig)
        ssim = calcular_ssim(region_proc, region_orig)

        # --- EAR / MAR en ambos paneles ---
        ear_o, mar_o = ear_mar_de(frame, fm_orig)
        ear_p, mar_p = ear_mar_de(mejorado, fm_proc)

        # --- FPS real del bucle (media movil 30) ---
        dt = time.perf_counter() - t0
        fps_actual = 1.0 / dt if dt > 0 else 0.0
        hist_fps.append(fps_actual)
        if len(hist_fps) > 30:
            hist_fps.pop(0)
        fps_avg = sum(hist_fps) / len(hist_fps)

        # --- Overlays panel mejorado (izquierda) ---
        texto(mejorado, "MEJORADO", (10, 22), scale=0.65, thick=2)
        texto(mejorado, f"Metodo  : {nombre}",         (10, 48))
        texto(mejorado, f"Archivo : {archivo}",         (10, 68))
        texto(mejorado, f"Pre/Post: {args.predenoise} / {args.denoise}", (10, 88))
        roi_label = "ROI ojos+boca" if roi_usado else ("frame completo (sin cara)" if args.roi == "yes" else "frame completo")
        texto(mejorado, f"Modo    : {roi_label}", (10, 108))
        base_y = 130
        if roi_rect is not None:
            x1, y1, x2, y2 = roi_rect
            cv2.rectangle(mejorado, (x1, y1), (x2, y2), (0, 255, 255), 1)
        if extra:
            texto(mejorado, f"Rama    : {extra}",       (10, base_y))
            base_y += 20
        texto(mejorado, f"FPS     : {fps_avg:.1f}",     (10, base_y))
        texto(mejorado, f"Brillo  : {brillo:.1f}",      (10, base_y + 20))
        psnr_str = "inf" if math.isinf(psnr) else f"{psnr:.1f} dB"
        texto(mejorado, f"PSNR    : {psnr_str}",        (10, base_y + 40))
        texto(mejorado, f"SSIM    : {ssim:.3f}",        (10, base_y + 60))
        if ear_p is not None:
            texto(mejorado, f"EAR     : {ear_p:.2f}",   (10, base_y + 85))
            texto(mejorado, f"MAR     : {mar_p:.2f}",   (10, base_y + 105))
        else:
            texto(mejorado, "Sin cara detectada", (10, base_y + 85), color=(0, 0, 255))

        # --- Overlays panel original (derecha) ---
        texto(frame, "ORIGINAL", (10, 22), scale=0.65, thick=2)
        texto(frame, f"Brillo : {brillo_orig:.1f}", (10, 48))
        if ear_o is not None:
            texto(frame, f"EAR    : {ear_o:.2f}", (10, 70))
            texto(frame, f"MAR    : {mar_o:.2f}", (10, 90))
        else:
            texto(frame, "Sin cara detectada", (10, 70), color=(0, 0, 255))

        grid = cv2.hconcat([mejorado, frame])
        cv2.imshow("Mejorado (izq)  |  Original (der)", grid)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
