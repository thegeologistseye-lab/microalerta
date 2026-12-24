"""Pasa los PNG de escena.py a los WebP de static/dispositivo. uso: python webp.py <carpeta con los PNG>  (numpy y opencv-python)"""
import sys
from pathlib import Path
import cv2, numpy as np

E, S = Path(sys.argv[1]), Path(__file__).resolve().parents[2] / "static" / "dispositivo"
S.mkdir(parents=True, exist_ok=True)


def borde(h, w, m):            # 0 en el borde de la imagen y 1 a m píxeles
    x, y = np.arange(w), np.arange(h)
    k = np.clip(np.minimum(np.minimum(x, x[::-1])[None], np.minimum(y, y[::-1])[:, None]) / m, 0, 1)
    return k * k * (3 - 2 * k)


def escribe(a, nombre):
    cv2.imwrite(str(S / nombre), np.clip(a, 0, 255).astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, 82])
    print(nombre, (S / nombre).stat().st_size // 1024, "KB")


for f in sorted(E.glob("*.png")):
    a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED).astype(np.float32)
    h, w = a.shape[:2]
    sombra = a[..., :3].max(-1) < 6                  # solo la sombra: negro translúcido; se desvanece antes de llegar al borde
    if f.stem in ("eco", "full"):
        sola = cv2.erode((sombra & (a[..., 3] < 250)).astype(np.uint8), np.ones((3, 3))) > 0
        a[..., 3] *= np.where(sola, borde(h, w, 90), np.maximum(borde(h, w, 90), borde(h, w, 26)))
        escribe(a, f.stem + ".webp")
    else:                                            # miniatura: recorte cuadrado al objeto, con 7 % de aire
        a[..., 3] *= np.where(sombra, borde(h, w, 40), borde(h, w, 3))
        y, x = np.where(cv2.morphologyEx((~sombra & (a[..., 3] > 90)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0)
        l, cx, cy = max(np.ptp(x), np.ptp(y)) * 1.14, (x.max() + x.min()) / 2, (y.max() + y.min()) / 2
        escribe(cv2.warpAffine(a, np.float32([[168 / l, 0, 84 - cx * 168 / l], [0, 168 / l, 84 - cy * 168 / l]]), (168, 168), flags=cv2.INTER_LINEAR), f.stem.removeprefix("pz_") + ".webp")
