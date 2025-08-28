# --- Camera Calibration from Photos (Chessboard) ---
# Works in: Google Colab or local VS Code (Python)
# If using Colab, ensure Runtime -> Change runtime type -> Python 3.
# If using VS Code, ensure: pip install opencv-python numpy matplotlib

import os, io, zipfile, glob, math
from pathlib import Path
import numpy as np
import cv2 as cv

# ---- Colab-friendly upload (safe to ignore if running locally) ----
IN_COLAB = False
try:
    from google.colab import files  # type: ignore
    IN_COLAB = True
except Exception:
    pass

# -------------------- USER OPTIONS --------------------
# If True, we try to infer chessboard INNER corners (columns, rows) automatically.
AUTO_DETECT_DIMS = True

# If you know your inner-corner grid, set this and set AUTO_DETECT_DIMS=False
# Example: a 10x7 printed grid of squares has 9x6 INNER corners.
MANUAL_INNER_CORNERS = (9, 6)  # (cols, rows), inner corners, NOT number of squares

# Physical square size in your chosen units (e.g., millimeters). Affects extrinsics scale only.
SQUARE_SIZE = 25.0

# Where images will be read from (created automatically on upload in Colab)
IMG_DIR = "calib_images"

# ------------------------------------------------------

def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)

def collect_images(img_dir: str):
    pats = ("*.jpg","*.jpeg","*.png","*.bmp","*.tif","*.tiff","*.webp","*.JPG","*.JPEG","*.PNG","*.BMP","*.TIF","*.TIFF","*.WEBP")
    files = []
    for ext in pats:
        files.extend(glob.glob(os.path.join(img_dir, "**", ext), recursive=True))
    files = sorted(files)
    return files

def upload_images_or_zip():
    """Colab helper: upload either multiple images or a single ZIP with images."""
    ensure_dir(IMG_DIR)
    if not IN_COLAB:
        return
    print("📤 Upload either multiple images or one ZIP (with images inside).")
    up = files.upload()
    if not up:
        raise RuntimeError("No files uploaded.")

    # If a single ZIP uploaded, extract it
    if len(up) == 1:
        fname = list(up.keys())[0]
        if fname.lower().endswith(".zip"):
            print(f"📦 Extracting: {fname}")
            with zipfile.ZipFile(io.BytesIO(up[fname])) as z:
                z.extractall(IMG_DIR)
        else:
            # Single non-zip: save it to folder
            with open(os.path.join(IMG_DIR, fname), "wb") as f:
                f.write(up[fname])
    else:
        # Multiple images: write them all
        for fname, data in up.items():
            with open(os.path.join(IMG_DIR, fname), "wb") as f:
                f.write(data)

def try_detect_dims_on_image(path, candidates):
    """Return best (cols, rows) that gives a detection on this image; else None."""
    img = cv.imread(path, cv.IMREAD_GRAYSCALE)
    if img is None:
        return None
    best = None
    for (cols, rows) in candidates:
        ret, _ = cv.findChessboardCorners(img, (cols, rows),
                                          flags=cv.CALIB_CB_ADAPTIVE_THRESH |
                                                cv.CALIB_CB_FAST_CHECK |
                                                cv.CALIB_CB_NORMALIZE_IMAGE)
        if ret:
            best = (cols, rows)
            break
    return best

def auto_detect_inner_corners(image_paths):
    """
    Scan a few candidate grid sizes and pick the one that matches the majority of images.
    Tries inner-corner grids from 4..12 in each dimension (common ranges).
    """
    if not image_paths:
        raise RuntimeError("No images to auto-detect grid from.")

    # Build candidate list (common ranges). You can tweak if needed.
    candidates = []
    for rows in range(4, 13):      # inner corner rows
        for cols in range(4, 13):  # inner corner cols
            if cols * rows >= 25:  # avoid too small patterns
                candidates.append((cols, rows))

    # Check a subset to be faster (up to first 12 images)
    subset = image_paths[:12]
    hits = {}

    for p in subset:
        found = try_detect_dims_on_image(p, candidates)
        if found:
            hits[found] = hits.get(found, 0) + 1

    if not hits:
        return None

    # Pick the (cols, rows) with the highest detections
    best_dims = max(hits.items(), key=lambda kv: kv[1])[0]
    return best_dims

def compute_reprojection_errors(objpoints, imgpoints, rvecs, tvecs, mtx, dist):
    total_err = 0
    per_view_errors = []
    for i in range(len(objpoints)):
        imgpoints2, _ = cv.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        err = cv.norm(imgpoints[i], imgpoints2, cv.NORM_L2) / math.sqrt(len(imgpoints2))
        per_view_errors.append(float(err))
        total_err += err**2
    rms = math.sqrt(total_err / len(objpoints)) if objpoints else float("nan")
    return rms, per_view_errors

def save_yaml(path, camera_matrix, dist_coeffs, image_size):
    fs = cv.FileStorage(path, cv.FILE_STORAGE_WRITE)
    fs.write("image_width", int(image_size[0]))
    fs.write("image_height", int(image_size[1]))
    fs.write("camera_matrix", camera_matrix)
    fs.write("distortion_coefficients", dist_coeffs)
    fs.release()

# ====== 1) (Colab) Upload images or zip ======
if IN_COLAB:
    upload_images_or_zip()

# ====== 2) Gather images ======
ensure_dir(IMG_DIR)
images = collect_images(IMG_DIR)
if not images:
    raise SystemExit(f"No images found in '{IMG_DIR}'. "
                     f"If using Colab, run the upload cell above. "
                     f"Or place images in {os.path.abspath(IMG_DIR)}.")

print(f"Found {len(images)} images.")

# ====== 3) Decide grid size ======
if AUTO_DETECT_DIMS:
    print("Auto-detecting inner-corner grid size...")
    dims = auto_detect_inner_corners(images)
    if dims is None:
        print("⚠️ Auto-detect failed; falling back to MANUAL_INNER_CORNERS =", MANUAL_INNER_CORNERS)
        dims = MANUAL_INNER_CORNERS
    else:
        print(f"✅ Auto-detected inner corners (cols, rows) = {dims}")
else:
    dims = MANUAL_INNER_CORNERS
    print(f"Using manual inner corners (cols, rows) = {dims}")

cols, rows = dims

# Prepare the template object points (0,0,0) ... ((cols-1)*SQUARE_SIZE, (rows-1)*SQUARE_SIZE, 0)
objp = np.zeros((rows * cols, 3), np.float32)
objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
objp *= float(SQUARE_SIZE)

objpoints = []  # 3D points in real world space
imgpoints = []  # 2D points in image plane
image_size = None

criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 1e-6)
good_count, bad_count = 0, 0

print("🔎 Detecting corners...")

for p in images:
    img_color = cv.imread(p, cv.IMREAD_COLOR)
    if img_color is None:
        bad_count += 1
        print(f"  [skip] Could not read: {p}")
        continue

    gray = cv.cvtColor(img_color, cv.COLOR_BGR2GRAY)
    if image_size is None:
        image_size = (gray.shape[1], gray.shape[0])

    ret, corners = cv.findChessboardCorners(gray, (cols, rows),
                                            flags=cv.CALIB_CB_ADAPTIVE_THRESH |
                                                  cv.CALIB_CB_FAST_CHECK |
                                                  cv.CALIB_CB_NORMALIZE_IMAGE)
    if ret:
        corners_refined = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        objpoints.append(objp.copy())
        imgpoints.append(corners_refined)
        good_count += 1
    else:
        bad_count += 1

print(f"✅ Detected corners in {good_count} image(s), failed in {bad_count}.")

if good_count < 5:
    raise SystemExit("Not enough valid calibration images (need ~10+ ideally). "
                     "Ensure clear chessboard views at different angles/distances.")

# ====== 4) Calibrate ======
print("📐 Running cv.calibrateCamera...")
ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv.calibrateCamera(
    objpoints, imgpoints, image_size, None, None
)

rms, per_view = compute_reprojection_errors(objpoints, imgpoints, rvecs, tvecs,
                                            camera_matrix, dist_coeffs)

print("\n=== Calibration Results ===")
print("RMS reprojection error:", rms)
print("Camera matrix (K):\n", camera_matrix)
print("Distortion coefficients [k1 k2 p1 p2 k3 ...]:\n", dist_coeffs.ravel())

# ====== 5) Save results (.npz + .yaml) ======
np.savez("calib_results.npz",
         camera_matrix=camera_matrix,
         dist_coeffs=dist_coeffs,
         rvecs=rvecs,
         tvecs=tvecs,
         image_size=image_size,
         rms=rms,
         per_view_errors=np.array(per_view, dtype=np.float32),
         square_size=SQUARE_SIZE,
         inner_corners=np.array([cols, rows], dtype=np.int32))

save_yaml("calibration.yaml", camera_matrix, dist_coeffs, image_size)
print("\nSaved:")
print(" - calib_results.npz")
print(" - calibration.yaml")

# ====== 6) Undistort a sample image for sanity check ======
try:
    sample_path = images[0]
    sample = cv.imread(sample_path, cv.IMREAD_COLOR)
    h, w = sample.shape[:2]
    newK, roi = cv.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), 1, (w, h))
    undist = cv.undistort(sample, camera_matrix, dist_coeffs, None, newK)
    # Save previews
    cv.imwrite("sample_original.jpg", sample)
    cv.imwrite("sample_undistorted.jpg", undist)
    print(f"\nPreview saved: sample_original.jpg, sample_undistorted.jpg (from {Path(sample_path).name})")
    if IN_COLAB:
        from IPython.display import Image, display
        print("Showing preview (downscaled):")
        display(Image("sample_original.jpg"))
        display(Image("sample_undistorted.jpg"))
except Exception as e:
    print("Undistort preview skipped:", e)
