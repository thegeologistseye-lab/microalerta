"""Contador de fibras en luz blanca: fotos por el ocular, con o sin tinción.

El papel filtro también está hecho de fibras, así que buscar «cosas oscuras y alargadas» da decenas de
falsas por foto. Aquí se promedia el brillo a lo largo de cada dirección: el grano del papel se cancela y
una fibra larga no. Las líneas que se despegan del papel se miden (largo, contraste contra los dos lados,
ancho parejo…) y un bosque de decisión, entrenado con las fibras que el equipo marcó a mano en sus fotos,
dice cuáles son fibras. Los trozos vecinos se unen y se cuentan una vez.

Entrega fibras *candidatas*: que sean de plástico solo lo confirma Raman o FTIR.

La app usa el mismo algoritmo en `static/contador.js` y el mismo `modelo_fibras.json`; si cambia algo aquí,
cambia allá (`tests/test_contador.py` compara los dos).
"""
import json
import math
import os

import cv2
import numpy as np

from .vision import campo

D = 1000                    # diámetro del campo en la imagen de trabajo (px): las medidas son relativas al campo
NA = 16                     # orientaciones
SIG = 1.4                   # ancho del filtro (px); se aplica a tamaño completo y a la mitad
PASOS = range(-12, 13, 2)   # promedio a lo largo de la línea
PESOS = [math.exp(-k * k / (2 * 5.5 ** 2)) for k in PASOS]
VEC = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))
OFF = np.arange(-10, 11)
ALTO, BAJO, MINIMO = 5.5, 2.8, 20       # z para iniciar y seguir una línea; largo mínimo (2 % del campo)
UMBRAL, HUECO = .4, 30                  # probabilidad para contar; distancia para unir trozos (3 % del campo)
RASGOS = ("largo", "prof_rel", "z20", "z", "esbeltez", "prof", "dos_lados", "prof20", "ancho_cv", "ancho90",
          "asim", "ruido_centro", "recta")


def preparar(img, c):
    """Recorta el campo y lo lleva a D píxeles de diámetro: imagen, máscara, zona útil y (x0, y0, escala)."""
    h, w = img.shape[:2]
    cx, cy, r = c or (w / 2, h / 2, math.hypot(w, h) / 2)   # sin círculo se usa el cuadro completo
    x0, y0 = int(max(cx - r, 0)), int(max(cy - r, 0))
    x1, y1 = int(min(cx + r, w)), int(min(cy + r, h))
    e = D / (2 * r)
    W, H = int((x1 - x0) * e) // 2 * 2, int((y1 - y0) * e) // 2 * 2
    p = cv2.resize(img[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_LINEAR)
    y, x = np.mgrid[0:H, 0:W]
    d2 = (x - (cx - x0) * e) ** 2 + (y - (cy - y0) * e) ** 2
    util = (d2 <= (.475 * D - 9) ** 2) & (x > 8) & (y > 8) & (x < W - 9) & (y < H - 9)
    return p, d2 <= (.475 * D) ** 2, util, (x0, y0, e)


# ---------------------------------------------------------------- filtros
def _media(x, m, k=43):
    b = lambda a: cv2.blur(cv2.blur(a, (k, k), borderType=cv2.BORDER_CONSTANT), (k, k), borderType=cv2.BORDER_CONSTANT)
    return b(x * m) / np.maximum(b(m.astype(np.float32)), 1e-3)


def brillo(p, m):
    """Logaritmo del brillo sin el fondo local: 0 = papel, negativo = más oscuro."""
    x = np.log(p.astype(np.float32) + 4).mean(axis=2)
    x = x - _media(x, m)
    x[~m] = 0
    return x


_t = np.arange(-5, 6)
_g = np.exp(-_t ** 2 / (2 * SIG ** 2)); _g /= _g.sum()
_g2 = (_t ** 2 / SIG ** 2 - 1) * _g; _g2 -= _g2.mean(); _g2 /= np.abs(_g2).sum() / 2
_g1 = _t * _g; _g1 = _g1 * math.sqrt(1 / (_g1 @ _t)) / SIG


def _correr(a, dy, dx):
    """a[y + dy, x + dx], con ceros fuera."""
    h, w = a.shape
    o = np.zeros_like(a)
    o[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)] = \
        a[max(dy, 0):h - max(-dy, 0), max(dx, 0):w - max(-dx, 0)]
    return o


def banco(x):
    """Respuesta de línea oscura (máximo entre orientaciones) y su orientación."""
    s = lambda kx, ky: cv2.sepFilter2D(x, cv2.CV_32F, kx, ky, borderType=cv2.BORDER_REPLICATE)
    xx, yy, xy = s(_g2, _g), s(_g, _g2), s(_g1, _g1)
    R, A, tot = np.full(x.shape, -1e9, np.float32), np.zeros(x.shape, np.uint8), sum(PESOS)
    for i in range(NA):
        c, n = math.cos(math.pi * i / NA), math.sin(math.pi * i / NA)
        r = np.float32(n * n) * xx - np.float32(2 * n * c) * xy + np.float32(c * c) * yy
        z = np.zeros_like(r)
        for k, w in zip(PASOS, PESOS):
            z += np.float32(w / tot) * _correr(r, math.floor(k * n + .5), math.floor(k * c + .5))
        g = z > R
        R[g], A[g] = z[g], i
    return R, A


def respuestas(L, mm):
    """Cuántas veces supera cada línea oscura el ruido del papel (z), y su orientación. Dos anchos: 1× y 2×."""
    h, w = mm.shape
    Z, O = np.full((h, w), -1e9, np.float32), np.zeros((h, w), np.uint8)
    for k in (1, 2):
        R, A = banco(cv2.resize(L, (w // k, h // k), interpolation=cv2.INTER_AREA) if k > 1 else L)
        v = R[mm[::k, ::k]]
        med = np.median(v)
        z = (R - med) / max(1.4826 * float(np.median(np.abs(v - med))), .006)
        if k > 1:
            z = cv2.resize(z, (w, h), interpolation=cv2.INTER_LINEAR)
            A = np.repeat(np.repeat(A, k, 0), k, 1)
        g = z > Z
        Z[g], O[g] = z[g], A[g]
    Z[~mm] = 0
    return Z, O


# ---------------------------------------------------------------- de píxeles a líneas
def _bil(M, y, x):
    h, w = M.shape
    y, x = np.clip(y, 0, h - 1.001), np.clip(x, 0, w - 1.001)
    i, j = np.floor(y).astype(int), np.floor(x).astype(int)
    a, b = y - i, x - j
    return (M[i, j] * (1 - a) + M[i + 1, j] * a) * (1 - b) + (M[i, j + 1] * (1 - a) + M[i + 1, j + 1] * a) * b


def _crestas(Z, O):
    """Máximos de Z a través de la línea, como máscara fina."""
    ys, xs = np.nonzero(Z > BAJO)
    a = O[ys, xs] * math.pi / NA
    ny, nx, z = np.cos(a), -np.sin(a), Z[ys, xs]
    k = (z >= _bil(Z, ys + ny, xs + nx)) & (z >= _bil(Z, ys - ny, xs - nx))
    b = np.zeros(Z.shape, np.uint8)
    b[ys[k], xs[k]] = 1
    return cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _adelgazar(b):
    """Esqueleto de un píxel (Guo-Hall: conserva las diagonales, que Zhang-Suen se come)."""
    b = np.pad(b.astype(bool), 1)
    while True:
        n = 0
        for paso in (0, 1):
            y, x = np.nonzero(b)
            p2, p3, p4, p5, p6, p7, p8, p9 = (b[y + i, x + j] for i, j in (
                (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)))
            suma = lambda *q: sum(a.astype(int) for a in q)
            c = suma(~p2 & (p3 | p4), ~p4 & (p5 | p6), ~p6 & (p7 | p8), ~p8 & (p9 | p2))
            v = np.minimum(suma(p9 | p2, p3 | p4, p5 | p6, p7 | p8), suma(p2 | p3, p4 | p5, p6 | p7, p8 | p9))
            m = (p2 | p3 | ~p5) & p4 if paso else (p6 | p7 | ~p9) & p8
            k = (c == 1) & (v >= 2) & (v <= 3) & ~m
            b[y[k], x[k]] = False
            n += int(k.sum())
        if n == 0:
            return b[1:-1, 1:-1].astype(np.uint8)


def _ordenar(q):
    """Píxeles de un tramo sin ramas, de punta a punta."""
    P = set(q)
    c = [next((a for a in q if sum((a[0] + i, a[1] + j) in P for i, j in VEC) <= 1), q[0])]
    P.discard(c[0])
    while True:
        s = next(((c[-1][0] + i, c[-1][1] + j) for i, j in VEC if (c[-1][0] + i, c[-1][1] + j) in P), None)
        if s is None:
            return np.array(c, float)
        c.append(s)
        P.discard(s)


def _tramos(s, minimo=5):
    """Corta el esqueleto en los cruces y devuelve cada tramo ordenado."""
    n = cv2.filter2D(s, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) * s
    s[cv2.dilate((n > 3).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    k, lab, st, _ = cv2.connectedComponentsWithStats(s, connectivity=8)
    q = []
    for i in range(1, k):
        if st[i, 4] >= minimo:
            x, y, w, h = st[i, :4]
            ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
            q.append(list(zip((ys + y).tolist(), (xs + x).tolist())))
    return [_ordenar(a) for a in sorted(q)]


def _unir(T, hueco=12, ang=45):
    """Une puntas cercanas y alineadas: la mejor pareja primero, cada punta una vez."""
    E = []
    for c in T:
        for q in (c[:8][::-1], c[-8:]):
            d = q[-1] - q[0]
            E.append((q[-1], d / (np.hypot(*d) + 1e-6)))
    if not E:
        return []
    P, V = np.array([e[0] for e in E]), np.array([e[1] for e in E])
    cs, C = math.cos(math.radians(ang)), []
    for a in range(len(E)):
        v = P - P[a]
        d = np.hypot(v[:, 0], v[:, 1])
        for b in np.nonzero(d <= hueco)[0]:
            if b // 2 > a // 2:
                al = -float(V[a] @ V[b])
                if al >= cs and (d[b] <= 2.5 or min(V[a] @ v[b], -V[b] @ v[b]) / d[b] >= cs):
                    C.append((float(d[b]) + 9 * (1 - al), a, int(b)))
    usa, padre = {}, list(range(len(T)))
    for _, a, b in sorted(C):
        ra, rb = _raiz(padre, a // 2), _raiz(padre, b // 2)
        if a not in usa and b not in usa and ra != rb:
            usa[a], usa[b], padre[ra] = b, a, rb
    out, visto = [], set()
    for p in range(len(E)):
        if p // 2 in visto or p in usa:
            continue
        q, L = p, []
        while True:
            visto.add(q // 2)
            L.append(T[q // 2] if q % 2 == 0 else T[q // 2][::-1])
            if q ^ 1 not in usa:
                break
            q = usa[q ^ 1]
        out.append(np.concatenate(L))
    return out


def _raiz(padre, i):
    while padre[i] != i:
        i = padre[i]
    return i


# ---------------------------------------------------------------- medidas y decisión
def _suave(c, k=7):
    if len(c) < k:
        return c
    n = k // 2
    q = np.vstack([np.repeat(c[:1], n, 0), c, np.repeat(c[-1:], n, 0)])
    s = np.cumsum(np.vstack([np.zeros((1, 2)), q]), 0)
    return (s[k:] - s[:-k]) / k


def rasgos(c, L, Z):
    """Medidas de una línea: largo, contraste contra los dos lados, ancho y forma. También su recorrido suavizado."""
    s = _suave(c)
    largo = float(np.hypot(*np.diff(s, axis=0).T).sum())
    t = np.empty_like(s)
    t[1:-1], t[0], t[-1] = s[2:] - s[:-2], s[1] - s[0], s[-1] - s[-2]
    t /= np.hypot(t[:, 0], t[:, 1])[:, None] + 1e-6
    pl = _bil(L, s[:, :1] + OFF * t[:, 1:], s[:, 1:] - OFF * t[:, :1])      # cortes perpendiculares a la fibra
    i, d, cen = pl[:, 1:6].mean(1), pl[:, 15:20].mean(1), pl[:, 9:12].mean(1)
    lados, menor = (i + d) / 2, np.minimum(i, d) - cen
    prof = float(np.median(lados - cen))
    osc = lados[:, None] - pl > np.maximum(lados - cen, .02)[:, None] / 2
    an = np.cumprod(osc[:, 10:], 1).sum(1) + np.cumprod(osc[:, 9::-1], 1).sum(1)
    ancho = float(np.median(an))
    v = _bil(Z, s[:, 0], s[:, 1])
    lg = lambda q: math.log(max(q, 1e-3))
    f = {"largo": lg(largo), "prof_rel": prof / (float(np.std(pl[:, [0, 1, 2, 3, 17, 18, 19, 20]])) + .02),
         "z20": math.log1p(max(float(np.percentile(v, 20)), 0)), "z": math.log1p(max(float(np.median(v)), 0)),
         "esbeltez": lg(largo / (ancho + 2)), "prof": prof,
         "dos_lados": float((menor > max(.03, .25 * prof)).mean()), "prof20": float(np.percentile(menor, 20)),
         "ancho_cv": float(np.std(an)) / (ancho + 1), "ancho90": lg(float(np.percentile(an, 90)) + 1),
         "asim": float(np.median(np.abs(i - d))), "ruido_centro": float(np.std(cen)),
         "recta": float(np.hypot(*(s[0] - s[-1])) / max(largo, 1))}
    return f, s, largo, ancho


def candidatas(img, c=None):
    """Todas las líneas que se despegan del papel: (rasgos, recorrido (y, x), largo, ancho) en la imagen de trabajo."""
    p, m, mm, geo = preparar(img, c)
    L = brillo(p, m)
    Z, O = respuestas(L, mm)
    n, lab = cv2.connectedComponents(_crestas(Z, O), connectivity=8)
    mx = np.zeros(n)
    ys, xs = np.nonzero(lab)
    np.maximum.at(mx, lab[ys, xs], Z[ys, xs])
    ok = mx > ALTO
    ok[0] = False
    out = [rasgos(c, L, Z) for c in _unir(_tramos(_adelgazar(ok[lab]))) if len(c) >= .75 * MINIMO]
    return [r for r in out if r[2] >= MINIMO and r[0]["z"] > math.log(4)], geo


_MODELO = None


def probabilidad(F):
    """Promedio de los árboles del modelo para una matriz de rasgos (en el orden de RASGOS)."""
    global _MODELO
    if _MODELO is None:
        with open(os.path.join(os.path.dirname(__file__), "modelo_fibras.json"), encoding="utf-8") as fh:
            _MODELO = json.load(fh)
        assert tuple(_MODELO["rasgos"]) == RASGOS
    o = []
    for f in F:
        s = 0
        for a in _MODELO["arboles"]:                        # nodo = [rasgo, corte, izquierda, derecha] u hoja = valor
            n = a[0]
            while isinstance(n, list):
                n = a[n[2] if f[n[0]] <= n[1] else n[3]]
            s += n
        o.append(s / len(_MODELO["arboles"]))
    return o


def contar(img, c="auto", umbral=UMBRAL):
    """Fibras candidatas de una foto. Devuelve (lista, campo): cada fibra trae `prob`, `largo` y `ancho` como
    fracción del diámetro del campo, y `lineas`, sus trazos [(x, y), …] en píxeles de la foto."""
    if c == "auto":
        c = campo(img)
    cs, (x0, y0, e) = candidatas(img, c)
    pr = probabilidad([[r[0][k] for k in RASGOS] for r in cs])
    cs = [(q, *r[1:]) for q, r in zip(pr, cs) if q >= umbral]
    padre = list(range(len(cs)))
    for a in range(len(cs)):                                # trozos de una misma fibra
        for b in range(a):
            A, B = cs[a][1][::2], cs[b][1][::2]
            if np.min((A[:, None, 0] - B[None, :, 0]) ** 2 + (A[:, None, 1] - B[None, :, 1]) ** 2) <= HUECO ** 2:
                padre[_raiz(padre, a)] = _raiz(padre, b)
    g = {}
    for a in range(len(cs)):
        g.setdefault(_raiz(padre, a), []).append(cs[a])
    out = []
    for t in g.values():
        t.sort(key=lambda q: -q[2])
        largo, ya = 0, []
        for q in t:                                         # un trazo pegado a otro no alarga la fibra
            s = q[1][::2]
            if ya:
                P = np.concatenate(ya)
                lejos = np.min((s[:, None, 0] - P[None, :, 0]) ** 2 + (s[:, None, 1] - P[None, :, 1]) ** 2, 1) > 144
                largo += q[2] * float(lejos.mean())
            else:
                largo = q[2]
            ya.append(s)
        out.append({"prob": max(q[0] for q in t), "largo": largo / D, "ancho": (t[0][3] or 1) / D,
                    "lineas": [[(float(x / e + x0), float(y / e + y0)) for y, x in q[1][::2]] for q in t]})
    out.sort(key=lambda f: -f["largo"])
    return out, c


def segmentar_fibras(img, c):
    """Fibras de `contar` dibujadas como etiquetas, con la misma forma de salida que las otras detecciones:
    (etiquetas int32, mapa de fibras, razón brillo/fondo, resumen, máscara) y la lista de fibras."""
    fs, c = contar(img, c)
    h, w = img.shape[:2]
    p, m, _, (x0, y0, e) = preparar(img, c)
    zona = np.exp(np.minimum(brillo(p, m), 0))
    W, H = min(w - x0, round(p.shape[1] / e)), min(h - y0, round(p.shape[0] / e))
    razon, mask, et = np.ones((h, w), np.float32), np.zeros((h, w), np.uint8), np.zeros((h, w), np.int32)
    razon[y0:y0 + H, x0:x0 + W] = cv2.resize(zona, (W, H), interpolation=cv2.INTER_LINEAR)
    mask[y0:y0 + H, x0:x0 + W] = cv2.resize(m.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_NEAREST)
    for i, f in enumerate(fs, 1):
        cv2.polylines(et, [np.round(q).astype(np.int32) for q in f["lineas"]], False, i, max(1, round(f["ancho"] * D / e)))
    u = {"fraccion_campo_util": float((mask > 0).mean()), "umbral_probabilidad": UMBRAL}
    return et, et > 0, razon, u, mask, fs
