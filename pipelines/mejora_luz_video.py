# =============================================================================
# FILE: mejora_luz_video.py
#
# Problem Analysis:
#   Same pipeline as mejora_luz.py (LiteIE enhancement + MediaPipe FaceMesh +
#   EAR-based drowsiness detection), but the source of frames is a VIDEO FILE
#   instead of a live webcam. This makes the script runnable on machines that
#   do not have a camera connected, and it also makes the results reproducible
#   because the same video produces the same sequence of frames every time —
#   useful for demos and debugging.
#   Set VIDEO_PATH to point at any .mp4/.avi/.mov file. The rest of the
#   pipeline (model loading, enhancement, landmarks, EAR, alert overlay) is
#   identical to the live version.
#
# IPO Model:
#   Input  : a video file at VIDEO_PATH, trained LiteIE weights at MODEL_PATH
#   Process: - load LiteIE once and move to GPU (or CPU if no GPU)
#            - open the video file with cv2.VideoCapture
#            - for each frame in the video:
#                * enhance lighting with LiteIE
#                * detect facial landmarks with MediaPipe FaceMesh
#                * compute and smooth EAR for both eyes
#                * raise drowsiness alert if EAR stays low long enough
#                * display the enhanced frame with overlays
#            - stop cleanly when the video ends or the user presses 'q'/ESC
#   Output : video window showing enhanced frames with EAR and alert overlays
# =============================================================================

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import mediapipe as mp
import math
import numpy as np
import torch
import torch.nn.functional as F
import model


# -----------------------------------------------------------------------------
# CONSTANTS
#
# VIDEO_PATH: change this to point at the video file you want to analyse.
#             accepts any format OpenCV can decode (.mp4, .avi, .mov, ...).
# -----------------------------------------------------------------------------
VIDEO_PATH = "data/test_video.mp4"
MODEL_PATH = "snapshots/epoth_199.pth"

LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

UMBRAL_EAR = 0.18
FRAMES_CERRADOS = 20


# -----------------------------------------------------------------------------
# LOAD LiteIE ONCE
#
# Problem Analysis:
#   Loading a neural network and copying its weights to the GPU is expensive
#   (tens of milliseconds). Doing it inside the frame loop would tank
#   performance. Loading it once at module level means each frame only pays
#   for the forward pass, which is very cheap thanks to the model's tiny size
#   (58 parameters, ~30-40 M MACs per frame).
#
# IPO Model:
#   Input  : MODEL_PATH (file with trained weights)
#   Process: - pick device: CUDA if available, otherwise CPU
#            - instantiate LiteIE and move it to that device
#            - load the saved state dict
#            - switch to eval mode (disables training-only behaviour)
#   Output : a ready-to-use 'litie' model object on the chosen device
# -----------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
litie = model.LiteIE().to(device)
litie.load_state_dict(torch.load(MODEL_PATH, map_location=device))
litie.eval()
print(f"LiteIE loaded on {device}")


# -----------------------------------------------------------------------------
# FUNCTION: distancia
#
# Problem Analysis:
#   Computes the straight-line (Euclidean) distance between two 2D points.
#   Used as a primitive for the EAR formula, which compares vertical vs.
#   horizontal distances between specific eye landmarks.
#
# IPO Model:
#   Input  : p1, p2 — each a tuple/list (x, y) in pixel coordinates
#   Process: - apply Pythagoras via math.hypot
#   Output : float — distance between the two points in pixels
# -----------------------------------------------------------------------------
def distancia(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


# -----------------------------------------------------------------------------
# FUNCTION: calcular_EAR
#
# Problem Analysis:
#   Computes the Eye Aspect Ratio: a number that drops sharply when the eye
#   closes. It is the ratio of the average of two vertical eye distances to
#   the horizontal eye distance. When the eye is open the verticals are large
#   compared to the horizontal, giving a high EAR; when it closes the
#   verticals shrink and EAR drops. This is the foundation for detecting
#   blinks and drowsiness.
#
# IPO Model:
#   Input  : puntos — list of 6 (x, y) tuples ordered as in MediaPipe:
#              [0]=outer corner, [3]=inner corner (horizontal pair)
#              [1],[5] and [2],[4] = upper/lower eyelid pairs (verticals)
#   Process: - measure vertical distances A and B
#            - measure horizontal distance C
#            - return (A + B) / (2.0 * C)
#   Output : float — the EAR value (typically 0.0 closed, 0.25+ open)
# -----------------------------------------------------------------------------
def calcular_EAR(puntos):
    A = distancia(puntos[1], puntos[5])
    B = distancia(puntos[2], puntos[4])
    C = distancia(puntos[0], puntos[3])
    return (A + B) / (2.0 * C)


# -----------------------------------------------------------------------------
# FUNCTION: mejorar_iluminacion
#
# Problem Analysis:
#   The real LiteIE inference step adapted for video frames. OpenCV gives us
#   frames as uint8 BGR images, but LiteIE wants float32 RGB tensors normalised
#   to [0,1] with shape (1, 3, H, W). On top of that, the conv layers in the
#   network require height and width to be multiples of 16. So this function
#   handles three jobs: format conversion, resizing the frame to a 16-multiple
#   resolution, and converting the output back into something cv2 can display.
#   Inference is wrapped in torch.inference_mode() which skips gradient
#   bookkeeping for a small speed boost.
#
# IPO Model:
#   Input  : frame — uint8 BGR numpy array of shape (H, W, 3) from the video
#   Process: - read original H, W
#            - round H and W down to nearest multiple of 16 (min 16)
#            - convert BGR → RGB, resize, normalise to [0,1] float32
#            - turn into a torch tensor of shape (1, 3, H', W') on the device
#            - run LiteIE forward pass
#            - bilinearly resize the output back to original H, W
#            - clamp to [0,1], move to CPU, scale to uint8, convert RGB → BGR
#   Output : enhanced frame, same shape and dtype as input (uint8 BGR)
# -----------------------------------------------------------------------------
def mejorar_iluminacion(frame):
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
# MAIN LOOP
#
# Problem Analysis:
#   Reads frames sequentially from the video file at VIDEO_PATH, enhances each
#   one with LiteIE, runs MediaPipe FaceMesh on the enhanced frame, computes
#   EAR, and triggers a drowsiness alert when the eyes stay closed long enough.
#   A short rolling average over the last 5 EAR readings is used to smooth out
#   single-frame jitter that could otherwise cause false positives.
#   The loop also calls cv2.waitKey with a delay derived from the video's FPS,
#   so playback runs at roughly real-time speed instead of as fast as the CPU
#   can process. Press 'q' or ESC to stop early.
#
# IPO Model:
#   Input  : video file at VIDEO_PATH
#   Process: - open the video and read its FPS
#            - warm up LiteIE with the first decoded frame
#            - rewind to frame 0 so no frame is skipped
#            - per frame:
#                * enhance with mejorar_iluminacion
#                * run FaceMesh to get landmarks
#                * extract left/right eye points, compute EAR for each
#                * smooth EAR with 5-frame moving average
#                * increment counter while EAR < threshold, reset otherwise
#                * if counter >= FRAMES_CERRADOS, draw "SOMNOLENCIA" alert
#                * draw EAR value and show the frame
#                * wait so playback matches the video's natural speed
#            - exit when video ends or user presses 'q'/ESC
#   Output : video window showing enhanced frames with EAR and alert overlays
# -----------------------------------------------------------------------------
contador = 0
historial_ear = []

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True
)

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: could not open video at {VIDEO_PATH}")
    raise SystemExit(1)

# Decide how long to wait between frames so playback matches real time.
# If FPS metadata is missing or zero, default to ~30 fps.
fps = cap.get(cv2.CAP_PROP_FPS)
frame_delay = int(1000 / fps) if fps and fps > 0 else 33

# Warm up the model with the first frame so the first real inference is fast,
# then rewind so we don't lose that frame from playback.
ret, first = cap.read()
if ret:
    _ = mejorar_iluminacion(first)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

while True:
    ret, frame = cap.read()
    if not ret:
        # End of video.
        break

    # APPLY LITE-IE ENHANCEMENT HERE
    frame = mejorar_iluminacion(frame)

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

            ear_actual = (ear_izq + ear_der) / 2.0

            historial_ear.append(ear_actual)
            if len(historial_ear) > 5:
                historial_ear.pop(0)

            ear = sum(historial_ear) / len(historial_ear)

            cv2.putText(frame, f"EAR: {ear:.2f}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if ear < UMBRAL_EAR:
                contador += 1
            else:
                contador = 0

            if contador >= FRAMES_CERRADOS:
                cv2.putText(frame, "SOMNOLENCIA DETECTADA!", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("Detector con LiteIE (video)", frame)

    key = cv2.waitKey(frame_delay)
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
