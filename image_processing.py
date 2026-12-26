import io
import cv2
import numpy as np
from PIL import Image as PILImage


def detect_real_format(raw):
    head = raw[:300].lower()
    if raw[:4] == b"\x89PNG":
        return "PNG"
    if raw[:2] == b"BM":
        return "BMP"
    if raw[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if raw[:4] == b"GIF8":
        return "GIF"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "WebP"
    if b"ftypavif" in raw[4:20].lower():
        return "AVIF"
    if b"ftypheic" in raw[4:20].lower() or b"ftypheix" in raw[4:20].lower():
        return "HEIC"
    if b"<svg" in head:
        return "SVG (vektör)"
    if b"<!doctype html" in head or b"<html" in head:
        return "HTML (web sayfası)"
    return "bilinmeyen veya bozuk dosya"


def load_binary_mask(path):
    with open(path, "rb") as f:
        raw = f.read()
    if not raw:
        raise ValueError("Seçilen dosya boş (0 bayt).")

    gray = None
    pil_err = None
    try:
        with PILImage.open(io.BytesIO(raw)) as pil_img:
            pil_img.seek(0)
            if pil_img.mode in ("I", "I;16", "I;16L", "I;16B", "I;16N"):
                arr16 = np.array(pil_img, dtype=np.float32)
                scale = 65535.0 if arr16.max() > 255.0 else 255.0
                gray = np.clip((arr16 / scale) * 255.0, 0, 255).astype(np.uint8)
            elif pil_img.mode in ("RGBA", "LA", "PA") or (
                pil_img.mode == "P" and "transparency" in pil_img.info
            ):
                rgba = pil_img.convert("RGBA")
                bg = PILImage.new("RGBA", rgba.size, (255, 255, 255, 255))
                bg.alpha_composite(rgba)
                gray = np.array(bg.convert("L"), dtype=np.uint8)
            else:
                gray = np.array(pil_img.convert("L"), dtype=np.uint8)
    except Exception as exc:
        pil_err = exc

    if gray is None:
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if img is None:
            real_fmt = detect_real_format(raw)
            raise ValueError(
                f"Dosya çözümlenemedi. Gerçek içerik: {real_fmt}. "
                f"Ödev için geçerli bir .png veya .bmp dosyası seçin. Detay: {pil_err}"
            )
        if img.dtype == np.uint16:
            img = (img / 257).astype(np.uint8)
        elif img.dtype == bool:
            img = img.astype(np.uint8) * 255
        elif img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        if img.ndim == 3 and img.shape[2] == 4:
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            bgr = img[:, :, :3].astype(np.float32)
            comp = bgr * alpha + 255.0 * (1.0 - alpha)
            gray = cv2.cvtColor(comp.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        elif img.ndim == 3 and img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif img.ndim == 3 and img.shape[2] == 2:
            alpha = img[:, :, 1:2].astype(np.float32) / 255.0
            lum = img[:, :, 0:1].astype(np.float32)
            gray = (lum * alpha + 255.0 * (1.0 - alpha))[:, :, 0].astype(np.uint8)
        elif img.ndim == 2:
            gray = img.copy()
        else:
            raise ValueError(f"Beklenmeyen görüntü boyutu: {img.shape}")

    _, mask = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    binary_disp = np.where(mask > 0, 0, 255).astype(np.uint8)
    return binary_disp, mask


def extract_shapes(mask):
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None or len(contours) == 0:
        return []

    hierarchy = hierarchy[0]

    def get_depth(idx):
        d = 0
        parent = hierarchy[idx][3]
        while parent != -1:
            d += 1
            parent = hierarchy[parent][3]
        return d

    shapes = []
    for i, h in enumerate(hierarchy):
        if get_depth(i) % 2 == 0 and len(contours[i]) >= 8 and abs(cv2.contourArea(contours[i])) >= 25.0:
            outer = contours[i][:, 0, :].astype(np.float64)
            holes = []
            child = h[2]
            while child != -1:
                if len(contours[child]) >= 8 and abs(cv2.contourArea(contours[child])) >= 16.0:
                    holes.append(contours[child][:, 0, :].astype(np.float64))
                child = hierarchy[child][0]
            shapes.append({"outer": outer, "holes": holes})
    return shapes
