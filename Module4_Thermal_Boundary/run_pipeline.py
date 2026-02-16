import os
import glob
import cv2
import numpy as np


# -------------------------
# Permanent paths (relative to THIS file, not where you run it from)
# -------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(ROOT, "thermal_images")
SAM2_DIR = os.path.join(ROOT, "sam2_masks")
OUT_DIR = os.path.join(ROOT, "outputs")

OUT_CV_MASKS = os.path.join(OUT_DIR, "cv_masks")
OUT_BOUNDARIES = os.path.join(OUT_DIR, "cv_boundaries")
OUT_OVERLAYS = os.path.join(OUT_DIR, "overlays")
OUT_COMPARISONS = os.path.join(OUT_DIR, "comparisons")
OUT_METRICS = os.path.join(OUT_DIR, "metrics")


# -------------------------
# Helpers
# -------------------------
def ensure_dirs():
    for d in [IMAGES_DIR, SAM2_DIR, OUT_DIR, OUT_CV_MASKS, OUT_BOUNDARIES, OUT_OVERLAYS, OUT_COMPARISONS, OUT_METRICS]:
        os.makedirs(d, exist_ok=True)


def find_images_recursive(base_dir):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(base_dir, "**", ext), recursive=True))
    # filter out weird hidden/system files
    paths = [p for p in paths if os.path.isfile(p)]
    return sorted(paths)


def base_name_no_ext(path):
    return os.path.splitext(os.path.basename(path))[0]


def to_gray(img):
    if img is None:
        return None
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def enhance_thermal(gray):
    """
    Robust enhancement for thermal images:
    - normalize to uint8
    - bilateral filter to preserve edges
    - CLAHE for contrast
    - light blur for stable thresholding
    """
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    den = cv2.bilateralFilter(gray, d=7, sigmaColor=40, sigmaSpace=40)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(den)

    blur = cv2.GaussianBlur(eq, (5, 5), 0)
    return blur


def initial_mask(enh):
    """
    Otsu threshold to separate hot object from background.
    Includes a safety inversion if the mask becomes mostly white.
    """
    _, mask = cv2.threshold(enh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Heuristic inversion if the mask is mostly white
    if (mask > 0).mean() > 0.6:
        mask = cv2.bitwise_not(mask)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)
    return mask


def keep_largest_component(mask):
    num, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if num <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = 1 + int(np.argmax(areas))
    return (labels == idx).astype(np.uint8) * 255


def refine_grabcut(img_bgr, seed_mask):
    """
    GrabCut refinement (classical, not ML).
    """
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)

    gc = np.zeros(seed_mask.shape, np.uint8)
    gc[seed_mask == 0] = cv2.GC_BGD
    gc[seed_mask > 0] = cv2.GC_PR_FGD

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)

    cv2.grabCut(img_bgr, gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)

    out = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k, iterations=2)
    return out


def find_boundary(mask):
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(mask), None
    c = max(contours, key=cv2.contourArea)
    boundary = np.zeros_like(mask)
    cv2.drawContours(boundary, [c], -1, 255, thickness=2)
    return boundary, c


def overlay_contour(img, contour):
    if img.ndim == 2:
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        vis = img.copy()
    if contour is not None:
        cv2.drawContours(vis, [contour], -1, (0, 255, 0), thickness=2)
    return vis


def load_sam2_mask(mask_path, target_shape):
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.shape != target_shape:
        m = cv2.resize(m, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    m = (m > 0).astype(np.uint8) * 255
    return m


def iou_dice(pred, gt):
    pred_b = pred > 0
    gt_b = gt > 0
    inter = np.logical_and(pred_b, gt_b).sum()
    union = np.logical_or(pred_b, gt_b).sum()
    iou = float(inter / union) if union > 0 else 0.0
    denom = pred_b.sum() + gt_b.sum()
    dice = float((2 * inter) / denom) if denom > 0 else 0.0
    return iou, dice


def save_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# -------------------------
# Main pipeline
# -------------------------
def main():
    ensure_dirs()

    image_paths = find_images_recursive(IMAGES_DIR)
    if not image_paths:
        print("\nERROR: No images found.")
        print(f"Put your 12 thermal images anywhere under:\n  {IMAGES_DIR}\n")
        print("Supported: .jpg .jpeg .png .bmp .tif .tiff")
        return

    sam2_available = os.path.isdir(SAM2_DIR) and (len(os.listdir(SAM2_DIR)) > 0)

    print(f"Found {len(image_paths)} thermal image(s).")
    print(f"SAM2 masks folder: {SAM2_DIR}  (present: {sam2_available})\n")

    matched_masks = 0

    for img_path in image_paths:
        name = base_name_no_ext(img_path)

        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"Skipping unreadable image: {img_path}")
            continue

        gray = to_gray(img)
        enh = enhance_thermal(gray)

        seed = initial_mask(enh)
        seed = keep_largest_component(seed)

        # GrabCut uses 3-channel; use original if color, else convert
        img_bgr = img if (img.ndim == 3) else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv_mask = refine_grabcut(img_bgr, seed)

        boundary_img, contour = find_boundary(cv_mask)
        overlay = overlay_contour(img if img.ndim == 3 else gray, contour)

        # Save OpenCV results
        cv2.imwrite(os.path.join(OUT_CV_MASKS, f"{name}_mask_cv.png"), cv_mask)
        cv2.imwrite(os.path.join(OUT_BOUNDARIES, f"{name}_boundary_cv.png"), boundary_img)
        cv2.imwrite(os.path.join(OUT_OVERLAYS, f"{name}_overlay_cv.png"), overlay)

        # SAM2 comparison (if mask exists)
        sam2_path = os.path.join(SAM2_DIR, f"{name}_mask.png")
        if os.path.exists(sam2_path):
            gt = load_sam2_mask(sam2_path, target_shape=cv_mask.shape)
            if gt is not None:
                matched_masks += 1
                iou, dice = iou_dice(cv_mask, gt)

                metrics_text = (
                    f"Image: {img_path}\n"
                    f"SAM2 Mask: {sam2_path}\n"
                    f"IoU: {iou:.4f}\n"
                    f"Dice: {dice:.4f}\n"
                )
                save_text(os.path.join(OUT_METRICS, f"{name}_metrics.txt"), metrics_text)

                # side-by-side comparison
                pred_vis = cv2.cvtColor(cv_mask, cv2.COLOR_GRAY2BGR)
                gt_vis = cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR)
                comp = np.hstack([pred_vis, gt_vis])
                cv2.putText(comp, "OpenCV Mask", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                cv2.putText(comp, "SAM2 Mask", (cv_mask.shape[1] + 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                cv2.imwrite(os.path.join(OUT_COMPARISONS, f"{name}_compare_cv_vs_sam2.png"), comp)

    print("Done.\n")
    print(f"OpenCV outputs saved under:\n  {OUT_DIR}")
    print(f"SAM2 comparisons produced for {matched_masks} image(s).")
    if matched_masks == 0:
        print("\nNOTE: No SAM2 masks matched.")
        print("To compare, place masks in sam2_masks/ named like:")
        print("  <imageBaseName>_mask.png  (white animal, black background)\n")


if __name__ == "__main__":
    main()
