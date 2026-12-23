"""Contador de fibras en luz blanca: campo del ocular, papel sintético con fibras conocidas y fotos reales."""
import os

import cv2
import numpy as np
import pytest

from microalerta_scan import fibras
from microalerta_scan.vision import campo

FOTOS = os.path.join(os.path.dirname(__file__), "..", "..", "static", "contador")


def papel(n_fibras, semilla=0, n_polvo=60, lado=1100):
    """Foto simulada por el ocular: papel con grano y hebras tenues, polvo compacto y n fibras oscuras."""
    r = np.random.default_rng(semilla)
    img = 175 + 14 * cv2.GaussianBlur(r.normal(size=(lado, lado)).astype(np.float32), (0, 0), 3) * 6
    hebras = np.zeros((lado, lado), np.float32)
    for _ in range(500):
        x, y, a, l = *r.uniform(0, lado, 2), r.uniform(0, np.pi), r.uniform(20, 70)
        cv2.line(hebras, (int(x), int(y)), (int(x + l * np.cos(a)), int(y + l * np.sin(a))), 1, 1, cv2.LINE_AA)
    img -= 18 * hebras
    for _ in range(n_polvo):
        x, y = r.uniform(120, lado - 120, 2)
        cv2.ellipse(img, (int(x), int(y)), (int(r.integers(3, 7)), int(r.integers(3, 6))), float(r.uniform(0, 180)), 0, 360, 60, -1)
    for k in range(n_fibras):                               # separadas: una por fila
        t = np.linspace(0, 1, 60)
        y0 = 260 + k * 580 / max(n_fibras - 1, 1)
        q = np.stack([330 + 430 * t, y0 + 25 * np.sin(4 * t + k)], 1)
        cv2.polylines(img, [np.round(q * 8).astype(np.int32)], False, 70, 4, cv2.LINE_AA, 3)
    img = cv2.GaussianBlur(img, (0, 0), 1)
    y, x = np.mgrid[0:lado, 0:lado]
    img[(x - lado / 2) ** 2 + (y - lado / 2) ** 2 > (.48 * lado) ** 2] = 6
    return cv2.merge([np.clip(img, 0, 255).astype(np.uint8)] * 3)


@pytest.mark.parametrize("n", [0, 1, 4])
def test_papel_con_fibras_conocidas(n):
    fs, c = fibras.contar(papel(n, semilla=n))
    assert c == pytest.approx((550, 550, 528), abs=6)
    assert len(fs) == n
    for f in fs:
        assert f["largo"] == pytest.approx(440 / 1056, rel=.12)      # como fracción del diámetro del campo


@pytest.mark.parametrize("foto, n", [("una-fibra", 1), ("dos-fibras", 2), ("solo-polvo", 0)])
def test_fotos_reales_del_piloto(foto, n):
    fs, _ = fibras.contar(cv2.imread(os.path.join(FOTOS, foto + ".webp")))
    assert len(fs) == n


def test_campo_con_el_filtro_tapando_la_mitad():
    """En las fotos del borde del filtro, la mitad oscura también es campo: antes el círculo salía más chico."""
    img = np.full((1200, 1000, 3), 5, np.uint8)
    cv2.circle(img, (500, 600), 420, (230, 230, 230), -1)
    y, x = np.mgrid[0:1200, 0:1000]
    img[((x - 500) ** 2 + (y - 600) ** 2 < 420 ** 2) & (y < 560)] = 55
    assert campo(img) == pytest.approx((500, 600, 420), abs=8)
    assert campo(np.full((300, 400, 3), 128, np.uint8)) is None


def test_scan_cuenta_fibras(tmp_path):
    import json
    from microalerta_scan.cli import main
    cv2.imwrite(str(tmp_path / "a.jpg"), papel(4, semilla=4))
    main(["scan", "--imagenes", str(tmp_path / "a.jpg"), "--deteccion", "fibras", "--diam-campo-um", "4500",
          "--salida", str(tmp_path / "out")])
    r = json.loads((tmp_path / "out" / "resultado.json").read_text(encoding="utf-8"))
    assert r["conteo"]["pcm"]["n_contado"] == 4 and r["conteo"]["por_forma"]["fibra"] == 4
    assert all(1600 < q["largo_um"] < 2150 for q in r["particulas"])     # 440 px de 1056 = 1.875 µm de 4.500
