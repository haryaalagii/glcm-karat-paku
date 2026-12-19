import cv2
import numpy as np
from skimage.feature import graycoprops

CONFIG = {
    "TARGET_HEIGHT": 800,
    "ROI_MARGIN": 5,
    "BG_KERNEL": 101,
    "K1": {"blur_kernel": (3, 3), "morph_kernel": (3, 3), "distance": 1},
    "K2": {"blur_kernel": (5, 5), "morph_kernel": (5, 5), "distance": 2},
    "K3": {"blur_kernel": (7, 7), "morph_kernel": (7, 7), "distance": 3},
}


def resize_proporsional(img_bgr, target_height=800):
    h, w = img_bgr.shape[:2]
    scale = target_height / float(h)
    new_w = int(w * scale)
    return cv2.resize(img_bgr, (new_w, target_height), interpolation=cv2.INTER_AREA)


def pra_proses_dan_roi(img_bgr, config_key="K1"):
    params = CONFIG[config_key]
    img_resized = resize_proporsional(img_bgr, CONFIG["TARGET_HEIGHT"])
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    # Blur awal sesuai konfigurasi (K1/K2/K3)
    b_k = params["blur_kernel"]
    blurred = cv2.GaussianBlur(gray, b_k, 0)

    # Background correction dengan morfologi CLOSE elips 101x101 + Otsu thresholding
    bg_k = CONFIG["BG_KERNEL"]
    kernel_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k))
    background = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, kernel_bg)
    diff = cv2.subtract(background, blurred)
    gray_norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)

    _, thresh = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Rapikan mask dengan operasi morfologi Closing lalu Opening
    m_k = params["morph_kernel"]
    kernel_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, m_k)
    closing = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_morph)
    mask_morph = cv2.morphologyEx(closing, cv2.MORPH_OPEN, kernel_morph)

    # Kontur terbesar sebagai objek paku
    contours, _ = cv2.findContours(
        mask_morph.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        raise ValueError("Objek paku tidak ditemukan.")

    largest = max(contours, key=cv2.contourArea)
    mask_full = np.zeros_like(mask_morph)
    cv2.drawContours(mask_full, [largest], -1, 255, thickness=cv2.FILLED)

    margin = CONFIG["ROI_MARGIN"]
    h, w = gray.shape
    x, y, bw, bh = cv2.boundingRect(largest)
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(w, x + bw + margin)
    y2 = min(h, y + bh + margin)

    roi_gray = gray[y1:y2, x1:x2]
    roi_rgb = img_rgb[y1:y2, x1:x2]
    mask_clean = mask_full[y1:y2, x1:x2]

    return img_resized, gray_norm, mask_clean, roi_gray, roi_rgb


def ekstrak_fitur_hsv(roi_rgb, roi_mask):
    if roi_rgb.shape[:2] != roi_mask.shape:
        raise ValueError("Ukuran ROI warna dan mask berbeda.")

    roi_hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
    piksel_hsv = roi_hsv[roi_mask > 0]
    if len(piksel_hsv) == 0:
        raise ValueError("Piksel HSV kosong.")

    return {
        "Hue": float(np.mean(piksel_hsv[:, 0])),
        "Saturation": float(np.mean(piksel_hsv[:, 1])),
        "Value": float(np.mean(piksel_hsv[:, 2])),
    }


def ekstrak_fitur_glcm(roi_gray, config_key="K1", roi_mask=None, roi_rgb=None):
    distance = int(CONFIG[config_key]["distance"])

    if roi_mask is None:
        roi_mask = np.ones_like(roi_gray, dtype=np.uint8) * 255

    if roi_gray.shape != roi_mask.shape:
        raise ValueError("Ukuran ROI grayscale dan mask berbeda.")
    if distance <= 0 or distance >= roi_gray.shape[1]:
        raise ValueError("Jarak GLCM tidak sesuai dengan ukuran ROI.")

    # Pasangan piksel horizontal (0 derajat) khusus di dalam objek paku
    a = roi_gray[:, :-distance]
    b = roi_gray[:, distance:]
    valid = (roi_mask[:, :-distance] > 0) & (roi_mask[:, distance:] > 0)

    if not np.any(valid):
        raise ValueError("Tidak ditemukan pasangan piksel valid untuk GLCM.")

    glcm = np.zeros((256, 256), dtype=np.float64)
    np.add.at(glcm, (a[valid], b[valid]), 1)
    np.add.at(glcm, (b[valid], a[valid]), 1)
    glcm /= glcm.sum()
    glcm_4d = glcm[:, :, None, None]

    fitur = {
        "Contrast": float(graycoprops(glcm_4d, "contrast")[0, 0]),
        "Correlation": float(np.nan_to_num(graycoprops(glcm_4d, "correlation")[0, 0])),
        "Energy": float(graycoprops(glcm_4d, "energy")[0, 0]),
        "Homogeneity": float(graycoprops(glcm_4d, "homogeneity")[0, 0]),
    }

    if roi_rgb is not None:
        fitur = {**ekstrak_fitur_hsv(roi_rgb, roi_mask), **fitur}

    return fitur
