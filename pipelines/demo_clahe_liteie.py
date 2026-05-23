# =============================================================================
# FILE: demo_clahe_liteie.py
#
# Live webcam demo that compares three things side by side:
#   - Original frame
#   - CLAHE-enhanced frame
#   - LiteIE-enhanced frame (real network from model.py, not a simulation)
#
# LiteIE is only applied when the average brightness drops below UMBRAL_BRILLO,
# mirroring the gating logic used elsewhere in this project. When brightness is
# high enough the LiteIE slot just shows the original frame so you can see when
# the network actually kicks in.
#
# Press 'q' or ESC to quit.
# =============================================================================

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import model
from utils.brightness import calcular_brillo
from utils.enhancement import aplicar_clahe


MODEL_PATH = "snapshots/epoth_199.pth"
UMBRAL_BRILLO = 100


# Load LiteIE once. Inside the frame loop we only pay for the forward pass.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
litie = model.LiteIE().to(device)
litie.load_state_dict(torch.load(MODEL_PATH, map_location=device))
litie.eval()
print(f"LiteIE loaded on {device}")


def aplicar_liteie(frame):
    # LiteIE wants float32 RGB in [0,1] with H and W as multiples of 16.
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


cap = cv2.VideoCapture(0)

# Warm up so the first real frame isn't slow.
ret, first = cap.read()
if ret:
    _ = aplicar_liteie(first)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (320, 240))

    brillo = calcular_brillo(frame)

    clahe_img = aplicar_clahe(frame)

    if brillo < UMBRAL_BRILLO:
        liteie_img = aplicar_liteie(frame)
        estado = "Baja luz -> aplicando LiteIE"
    else:
        liteie_img = frame
        estado = "Luz normal"

    top = cv2.hconcat([frame, clahe_img])
    bottom = cv2.hconcat([liteie_img, frame])
    grid = cv2.vconcat([top, bottom])

    cv2.putText(grid, f"Brillo: {brillo:.2f}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(grid, estado, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imshow("Comparacion (Original | CLAHE | LiteIE)", grid)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
