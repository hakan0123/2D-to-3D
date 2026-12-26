import os
import re
import cv2
import matplotlib
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "input_images")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
REPORT_PATH = os.path.join(BASE_DIR, "Sonuç.pdf")

MATERIALS = {
    "Kobalt Mavi": {"base": (0.12, 0.50, 0.96), "spec": 0.62, "shiny": 48.0, "rim": 0.55},
    "Zümrüt": {"base": (0.07, 0.72, 0.54), "spec": 0.55, "shiny": 42.0, "rim": 0.52},
    "Altın Bakır": {"base": (0.92, 0.56, 0.16), "spec": 0.78, "shiny": 58.0, "rim": 0.60},
    "Yakut": {"base": (0.88, 0.18, 0.28), "spec": 0.64, "shiny": 46.0, "rim": 0.50},
    "Gümüş": {"base": (0.76, 0.81, 0.88), "spec": 0.82, "shiny": 64.0, "rim": 0.62},
}
DEFAULT_MATERIAL = "Kobalt Mavi"


def ensure_dirs():
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)


def get_input_files():
    if not os.path.isdir(INPUT_DIR):
        return []
    return sorted(
        f for f in os.listdir(INPUT_DIR)
        if f.lower().endswith((".png", ".bmp"))
    )


def safe_stem(filename):
    stem = os.path.splitext(filename)[0]
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", stem)
    return cleaned if cleaned else "model"


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError("Görüntü kaydedilemedi: " + path)
    buf.tofile(path)


def register_turkish_fonts():
    mpl_ttf = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    candidates = [
        (os.path.join(mpl_ttf, "DejaVuSans.ttf"), os.path.join(mpl_ttf, "DejaVuSans-Bold.ttf")),
        (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf"),
        (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf"),
    ]
    for regular, bold in candidates:
        if os.path.exists(regular) and os.path.exists(bold):
            if "TRFont" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("TRFont", regular))
                pdfmetrics.registerFont(TTFont("TRFont-Bold", bold))
                pdfmetrics.registerFontFamily(
                    "TRFont",
                    normal="TRFont",
                    bold="TRFont-Bold",
                    italic="TRFont",
                    boldItalic="TRFont-Bold",
                )
            return "TRFont", "TRFont-Bold"
    return "Helvetica", "Helvetica-Bold"
