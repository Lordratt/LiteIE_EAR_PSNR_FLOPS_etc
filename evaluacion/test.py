# =============================================================================
# FILE: test.py
#
# Problem Analysis:
#   This script is the inference pipeline for the LiteIE low-light image
#   enhancement model. Its job is to take dark/underexposed images, run them
#   through the trained neural network, and save the brightened results to disk.
#   It also measures and reports how long the model takes per image, which is
#   useful for benchmarking speed. It does NOT compute quality metrics (PSNR,
#   SSIM, LPIPS) — that is eval_en.py's job.
#
# IPO Model:
#   Input  : images inside data/test_data/, trained weights at snapshots/epoth_199.pth
#   Process: - load model weights
#            - collect all image paths from the input directory
#            - for each image: resize, convert to tensor, run through LiteIE,
#              resize back, save to data/result/
#            - track inference time per image (skipping first as GPU warmup)
#   Output : enhanced images saved to data/result/, timing summary printed to console
# =============================================================================

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import glob
import torch
import torchvision
import numpy as np
from PIL import Image
import torch.nn.functional as F
import model

TEST_DATA_DIR = "data/test_data/"
RESULT_BASE_DIR = "data/result/"
MODEL_PATH = "snapshots/epoth_199.pth"


# -----------------------------------------------------------------------------
# FUNCTION: count_params
#
# Problem Analysis:
#   PyTorch models are made of layers, and each layer has learnable weights
#   (parameters). This function sums up the total number of individual numbers
#   stored across all those weight tensors. It's a standard way to measure how
#   "big" a model is — the lower the count, the lighter the model.
#
# IPO Model:
#   Input  : net — a PyTorch nn.Module (the model)
#   Process: - iterate over every parameter tensor in the model
#            - call .numel() on each to count how many numbers it holds
#            - sum them all together
#   Output : integer — total number of learnable parameters
# -----------------------------------------------------------------------------
def count_params(net):
    return sum(p.numel() for p in net.parameters())


# -----------------------------------------------------------------------------
# FUNCTION: iter_image_paths
#
# Problem Analysis:
#   The input images may be organised in nested subfolders. This function
#   recursively walks the entire directory tree starting from root_dir and
#   collects every file that looks like an image (by checking its extension).
#   It returns a flat list of full paths so the rest of the code doesn't have
#   to think about folder structure at all.
#
# IPO Model:
#   Input  : root_dir — string path to the root directory to search
#   Process: - use os.walk() to visit every subfolder recursively
#            - for each file, check if its extension is png/jpg/jpeg/bmp
#            - build the full path with os.path.join and add it to the list
#   Output : list of strings — full file paths to every image found
# -----------------------------------------------------------------------------
def iter_image_paths(root_dir):
    img_paths = []
    for r, _, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                img_paths.append(os.path.join(r, f))
    return img_paths


# -----------------------------------------------------------------------------
# FUNCTION: make_result_path
#
# Problem Analysis:
#   The result image needs to be saved somewhere. This function figures out
#   where by transforming the input image path into a matching output path.
#   If the image came from test_data/, it mirrors the same subfolder structure
#   inside result/ so the organisation is preserved. If the path doesn't
#   contain "test_data", it falls back to saving directly in RESULT_BASE_DIR.
#
# IPO Model:
#   Input  : image_path — string, full path to the source image
#   Process: - if "test_data" appears in the path, replace that segment with
#              "result" to mirror the folder structure
#            - otherwise, extract just the filename and place it in RESULT_BASE_DIR
#   Output : string — the full destination path where the result should be saved
# -----------------------------------------------------------------------------
def make_result_path(image_path):
    if "test_data" in image_path:
        return image_path.replace("test_data", "result")

    filename = os.path.basename(image_path)
    return os.path.join(RESULT_BASE_DIR, filename)


# -----------------------------------------------------------------------------
# FUNCTION: to_tensor_rgb_01
#
# Problem Analysis:
#   PyTorch models expect input in a specific format that is different from how
#   PIL images are stored. PIL uses integers (0–255), stores pixels as rows of
#   [R,G,B] triplets (HxWxC), and has no batch dimension. The model needs
#   floats in [0,1], channels first (CxHxW), and a batch dimension at the
#   front (1xCxHxW). This function handles the entire conversion in one place.
#
# IPO Model:
#   Input  : pil_img — a PIL.Image object in RGB mode
#   Process: - convert to a float32 numpy array
#            - divide by 255.0 to scale pixel values from [0,255] to [0.0,1.0]
#            - use .permute(2,0,1) to reorder axes from HxWxC to CxHxW
#            - use .unsqueeze(0) to add the batch dimension → 1xCxHxW
#   Output : torch.Tensor of shape (1, 3, H, W) with float32 values in [0.0, 1.0]
# -----------------------------------------------------------------------------
def to_tensor_rgb_01(pil_img):
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


# -----------------------------------------------------------------------------
# FUNCTION: process_image
#
# Problem Analysis:
#   This is the core function of the script. It handles everything needed to
#   enhance one image: loading it, preparing it for the model, running it
#   through the network, and saving the result. Two details worth noting:
#   (1) The image is resized to dimensions that are multiples of 16, because
#   the convolutional layers require that. After inference the result is scaled
#   back to the original resolution so no information is lost in the output.
#   (2) The first call is used as a GPU warmup — CUDA takes extra time the
#   first time it runs, which would make the first image's timing unfairly slow.
#   warmup_state is a dict so this flag persists across calls.
#
# IPO Model:
#   Input  : net          — the loaded LiteIE model (on GPU)
#            image_path   — string, path to the image to process
#            warmup_state — dict with key "first": True/False, tracks warmup
#   Process: - open image and read its original width/height
#            - round width and height down to the nearest multiple of 16
#            - resize image to those rounded dimensions
#            - convert to tensor and move to GPU
#            - if first image: run a silent warmup pass, set warmup_state["first"]=False
#            - time a real forward pass through the model
#            - interpolate (resize) the output back to the original resolution
#            - determine the output file path and create any missing directories
#            - save the enhanced image
#   Output : tuple (elapsed, result_path)
#              elapsed     — float, seconds taken for the forward pass
#              result_path — string, path where the result was saved
# -----------------------------------------------------------------------------
def process_image(net, image_path, warmup_state):
    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    rw = max(16, (w // 16) * 16)
    rh = max(16, (h // 16) * 16)

    img_resized = img.resize((rw, rh))
    data = to_tensor_rgb_01(img_resized).cuda(non_blocking=True)

    # warmup：避免第一次耗时偏大
    if warmup_state["first"]:
        _ = net(data)
        torch.cuda.synchronize()
        warmup_state["first"] = False

    start = time.time()
    enhanced = net(data)
    torch.cuda.synchronize()
    elapsed = time.time() - start

    enhanced_resized = F.interpolate(
        enhanced, size=(h, w), mode="bilinear", align_corners=False
    )

    result_path = make_result_path(image_path)
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    torchvision.utils.save_image(enhanced_resized, result_path)

    return elapsed, result_path

""
# -----------------------------------------------------------------------------
# FUNCTION: main
#
# Problem Analysis:
#   main() is the entry point that ties the whole script together. It validates
#   that the required inputs exist (input folder, CUDA-capable GPU), loads the
#   model weights from disk, then loops over every image and calls process_image.
#   After all images are done it prints a summary: how many images were processed
#   and the average inference time. This function contains no logic of its own —
#   it delegates everything to the helper functions above.
#
# IPO Model:
#   Input  : none — reads TEST_DATA_DIR and MODEL_PATH from module-level constants
#   Process: - check that TEST_DATA_DIR exists, abort with message if not
#            - check that a CUDA GPU is available, raise error if not
#            - instantiate LiteIE, move it to GPU, load saved weights, set eval mode
#            - collect all image paths with iter_image_paths
#            - loop: call process_image for each, accumulate elapsed time
#            - compute average time over all images (excluding warmup overhead)
#   Output : enhanced images on disk (via process_image), timing summary on console
# -----------------------------------------------------------------------------
def main():
    print("🚀 Starting inference (save results only)...")

    if not os.path.exists(TEST_DATA_DIR):
        print(f"❌ Error: input directory does not exist: {TEST_DATA_DIR}")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available: this script requires a GPU.")

    # Load model
    net = model.LiteIE().cuda()
    state = torch.load(MODEL_PATH, map_location="cuda")
    net.load_state_dict(state)
    net.eval()

    total_params = count_params(net)
    print(f"✅ Model parameters: {total_params:,}")

    img_list = iter_image_paths(TEST_DATA_DIR)
    if not img_list:
        print("⚠️ No images found.")
        return

    warmup_state = {"first": True}
    total_time = 0.0
    processed = 0

    with torch.inference_mode():
        for img_path in img_list:
            print(f"Processing: {img_path}")
            one_time, out_path = process_image(net, img_path, warmup_state)
            total_time += one_time
            processed += 1
            print(f"  -> saved: {out_path} | {one_time:.4f}s")

    avg_time = total_time / max(1, processed)
    print("\n" + "=" * 30)
    print(f"✅ Done. Processed {processed} images.")
    print(f"⏱️ Avg runtime: {avg_time:.4f} s/image")
    print(f"📁 Results saved under: {RESULT_BASE_DIR}")
    print("=" * 30)


if __name__ == "__main__":
    main()
