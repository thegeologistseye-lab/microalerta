"""El contador de la app (static/contador.js) da lo mismo que el del programa (scan/microalerta_scan/fibras.py)."""
import json
import pathlib
import shutil
import subprocess
import sys

import pytest

RAIZ = pathlib.Path(__file__).resolve().parent.parent
FOTOS = {"una-fibra": 1, "dos-fibras": 2, "solo-polvo": 0}
JS = """const C=require(process.argv[1]),fs=require('fs'),m=JSON.parse(fs.readFileSync(process.argv[2]));
const r=C.contar(new Uint8ClampedArray(fs.readFileSync(process.argv[3])),+process.argv[4],+process.argv[5],m);console.log(JSON.stringify(r))"""


def test_mismo_modelo():
    assert (RAIZ / "static/modelo_fibras.json").read_bytes() == (RAIZ / "scan/microalerta_scan/modelo_fibras.json").read_bytes()


@pytest.mark.skipif(not shutil.which("node"), reason="hace falta Node para correr el contador de la app")
@pytest.mark.parametrize("foto", FOTOS)
def test_contador_igual_al_programa(foto, tmp_path):
    cv2 = pytest.importorskip("cv2")
    sys.path.insert(0, str(RAIZ / "scan"))
    from microalerta_scan import fibras
    img = cv2.imread(str(RAIZ / "static/contador" / f"{foto}.webp"))
    cv2.cvtColor(img, cv2.COLOR_BGR2RGBA).tofile(tmp_path / "foto.bin")
    s = subprocess.run(["node", "-e", JS, str(RAIZ / "static/contador.js"), str(RAIZ / "static/modelo_fibras.json"),
                        str(tmp_path / "foto.bin"), str(img.shape[1]), str(img.shape[0])], capture_output=True, text=True, check=True)
    js, (py, campo) = json.loads(s.stdout), fibras.contar(img)
    assert len(js["fibras"]) == len(py) == FOTOS[foto]
    assert js["campo"] == pytest.approx(campo, rel=.01)
    for a, b in zip(js["fibras"], py):
        assert a["largo"] == pytest.approx(b["largo"], rel=.03) and a["prob"] == pytest.approx(b["prob"], abs=.05)
