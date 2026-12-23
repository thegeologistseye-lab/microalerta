"""Campos solapados del mosaico: cada partícula y cada punto del filtro se cuentan una sola vez.

Cuando las fotos se solapan (10–20 % recomendado para absorber el juego de la platina), una
partícula en la franja común aparece en dos campos.
- Partículas enteras: las detecciones de campos vecinos con casi la misma posición sobre el disco y
  tamaño parecido son la misma partícula ("gemelas"). Se cuenta una vez, en el campo cuyo centro
  está más cerca de su posición promedio. Si el vecino no la detectó, se cuenta igual.
- Trozos: una partícula cortada por el borde de la foto no se cuenta en ese campo. Si ningún campo
  la ve entera (fibra más larga que el solape), sus trozos se agrupan y se cuenta una vez.
- Área: cada punto del filtro "pertenece" al campo cuyo centro está más cerca, entre los campos que
  lo ven. El área analizada es la unión de los campos, sin contar dos veces la franja común.

Supone que los ejes de la imagen coinciden con los de la platina (x a la derecha, y hacia abajo).
"""
import numpy as np
import cv2

ESCALA = 8  # submuestreo de las máscaras para calcular áreas


class Campo:
    def __init__(self, nombre, x_mm, y_mm, um_px, mask):
        self.nombre = nombre
        self.x, self.y = x_mm, y_mm
        self.um_px = um_px
        self.h, self.w = mask.shape[:2]
        self.mask_s = cv2.resize((mask > 0).astype(np.uint8), (max(1, self.w // ESCALA), max(1, self.h // ESCALA)),
                                 interpolation=cv2.INTER_NEAREST).astype(bool)
        self.mask_e = cv2.erode(self.mask_s.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

    def a_mm(self, cx_px, cy_px):
        return (self.x + (cx_px - self.w / 2) * self.um_px / 1000,
                self.y + (cy_px - self.h / 2) * self.um_px / 1000)

    def ve(self, xs, ys, holgura=False):
        """¿Qué puntos del filtro (mm) caen dentro de la zona útil de este campo?
        Con holgura=True exige además un margen respecto del borde (para "ver entera" una partícula)."""
        px = (np.asarray(xs) - self.x) * 1000 / self.um_px + self.w / 2
        py = (np.asarray(ys) - self.y) * 1000 / self.um_px + self.h / 2
        ix = np.floor(px / ESCALA).astype(int)
        iy = np.floor(py / ESCALA).astype(int)
        hs, ws = self.mask_s.shape
        ok = (ix >= 0) & (iy >= 0) & (ix < ws) & (iy < hs)
        res = np.zeros(ok.shape, bool)
        res[ok] = (self.mask_e if holgura else self.mask_s)[iy[ok], ix[ok]]
        return res


def _orientar(P, F, um, w, h):
    """Matriz 2×2 que lleva las posiciones de la platina a los ejes de la foto: giro del celular o la cámara,
    sentido de cada motor y escala. Compara vecinos sin suponer hacia dónde se movió la imagen; None si no alcanza."""
    n = len(P)
    D = P[None] - P[:, None]                                         # D[i, j] = cuánto avanzó la platina de i a j
    L = np.hypot(D[..., 0], D[..., 1]) + np.eye(n) * 1e9
    paso = L.min()
    ys, xs = np.fft.fftfreq(2 * h, 1 / (2 * h))[:, None] * um / 1000, np.fft.fftfreq(2 * w, 1 / (2 * w))[None, :] * um / 1000
    dist, V = np.hypot(xs, ys), []
    for eje in (0, 1):
        q = [(i, j) for i in range(n) for j in range(n) if L[i, j] < 1.5 * paso and D[i, j, eje] > .8 * L[i, j]]
        for i, j in q[::max(1, len(q) // 10)]:                       # unas 10 parejas por eje, repartidas
            c, area = _parecido(F[i], F[j], (2 * h, 2 * w))
            c[(area < .1 * w * h) | (dist < .6 * L[i, j]) | (dist > 1.4 * L[i, j])] = -1
            y, x = np.unravel_index(int(np.argmax(c)), c.shape)
            if c[y, x] > .25:
                V.append((eje, D[i, j], np.array([xs[0, x], ys[y, 0]])))
    mejor, k = None, 0
    for a in (v for v in V if v[0] == 0):
        for b in (v for v in V if v[0] == 1):
            M = np.column_stack([a[2], b[2]]) @ np.linalg.inv(np.column_stack([a[1], b[1]]))
            sv = np.linalg.svd(M, compute_uv=False)
            si = [v for v in V if np.hypot(*(M @ v[1] - v[2])) < .25]
            if sv[1] > .6 and sv[0] < 1.5 and sv[0] < 1.2 * sv[1] and len(si) > k:
                mejor, k = si, len(si)
    if k < max(4, .4 * len(V)):
        return None
    X, Y = np.array([v[1] for v in mejor]), np.array([v[2] for v in mejor])
    return np.linalg.lstsq(X, Y, rcond=None)[0].T


def _parecido(A, B, forma):
    """Correlación normalizada entre dos fotos para todos los corrimientos posibles, y el área que comparten."""
    (a, a2, u), (b, b2, v) = A, B
    corr = lambda p, q: np.fft.irfft2(p * np.conj(q), forma)
    return corr(a, b) / np.sqrt(np.maximum(corr(a2, v) * corr(u, b2), 1e-3)), corr(u, v)


def refinar_posiciones(fotos, pos, um_px, mascaras=None, margen_mm=0.3, tira=0.01):
    """Corrige las posiciones de la platina con las propias fotos: la franja que comparten dos campos vecinos
    dice cuánto se movió de verdad. Así bastan engranajes impresos y motores baratos, y no importa el ángulo en
    que quedó el celular.

    fotos: {campo: imagen en grises}. pos: {campo: (x_mm, y_mm)} nominales. mascaras: {campo: zona útil} si el
    campo es redondo (celular por el ocular). Devuelve las posiciones corregidas, en los ejes de la foto, y un
    resumen: giro (°), error corregido (µm, mediana y máximo) y cuántas parejas de vecinos calzaron. `tira` es
    cuánto pesa la posición nominal frente a una pareja: solo ancla el conjunto."""
    n = [k for k in pos if k in fotos]
    if len(n) < 2:
        return dict(pos), None
    esc = min(1.0, 330.0 / max(max(f.shape) for f in fotos.values()))
    um = um_px / esc
    F = []
    for k in n:
        g = cv2.resize(fotos[k], None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA).astype(np.float32)
        g = np.log(g + 4)
        g = np.clip(g - cv2.GaussianBlur(g, (0, 0), 6), -.5, .5)      # solo el detalle: sin luz despareja
        h, w = g.shape
        u = np.ones_like(g)
        if mascaras:
            u = (cv2.resize(mascaras[k], (w, h), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
        F.append([np.fft.rfft2(q, (2 * h, 2 * w)) for q in (g * u, g * g * u, u)])
    h2, w2, m = 2 * h, 2 * w, int(margen_mm * 1000 / um)
    P = np.array([pos[k] for k in n], float)
    M = _orientar(P, F, um, w, h)
    if M is not None:
        P = P @ M.T
    A, B, buenas = np.eye(len(n)) * tira, P * tira, 0
    for i in range(len(n)):
        for j in range(i + 1, len(n)):
            dx, dy = (P[j] - P[i]) * 1000 / um                        # cuánto se corre el contenido entre i y j (px)
            if (1 - abs(dx) / w) * (1 - abs(dy) / h) < .05 or abs(dx) >= w or abs(dy) >= h:
                continue
            c, area = _parecido(F[i], F[j], (h2, w2))
            ys, xs = np.arange(round(dy) - m, round(dy) + m + 1), np.arange(round(dx) - m, round(dx) + m + 1)
            z = np.ix_(ys % h2, xs % w2)
            c, area = c[z], area[z]
            c[(area < .03 * w * h) | (np.abs(ys)[:, None] >= h) | (np.abs(xs)[None, :] >= w)] = -1
            y, x = np.unravel_index(int(np.argmax(c)), c.shape)
            resto = c.copy()
            resto[max(y - 4, 0):y + 5, max(x - 4, 0):x + 5] = -1
            if c[y, x] < .25 or c[y, x] - resto.max() < .08 or not (0 < y < 2 * m and 0 < x < 2 * m):
                continue                                              # franja sin detalle: manda la posición nominal
            sub = lambda q, r, t: 0.0 if 2 * r - q - t <= 0 else (t - q) / (2 * (2 * r - q - t))
            d = np.array([xs[x] + sub(*c[y, x - 1:x + 2]), ys[y] + sub(*c[y - 1:y + 2, x])]) * um / 1000
            A[i, i] += 1; A[j, j] += 1; A[i, j] -= 1; A[j, i] -= 1
            B[i] -= d; B[j] += d
            buenas += 1
    Q = np.linalg.solve(A, B)
    e = np.hypot(*(Q - P).T) * 1000
    giro = None if M is None else round(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), 1)
    return ({**pos, **{k: (float(x), float(y)) for k, (x, y) in zip(n, Q)}},
            {"giro_grados": giro, "mediana_um": round(float(np.median(e)), 1), "maximo_um": round(float(e.max()), 1),
             "parejas": buenas})


def _dueno(campos, xs, ys, cercanos):
    """Índice del campo dueño de cada punto (−1 si ningún campo lo ve)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    mejor = np.full(xs.shape, -1)
    dmin = np.full(xs.shape, np.inf)
    for j in cercanos:
        c = campos[j]
        d = (xs - c.x) ** 2 + (ys - c.y) ** 2
        v = c.ve(xs, ys) & (d < dmin)
        mejor[v] = j
        dmin[v] = d[v]
    return mejor


def resolver_solapes(campos, particulas):
    """Marca en cada partícula `fuera_de_su_zona` y devuelve el área propia (mm²) de cada campo.

    campos: lista de Campo. particulas: dicts con 'campo', 'cx_px', 'cy_px'.
    """
    idx = {c.nombre: i for i, c in enumerate(campos)}
    radio = [np.hypot(c.w, c.h) / 2 * c.um_px / 1000 for c in campos]

    def vecinos(i):
        c = campos[i]
        return [j for j, o in enumerate(campos)
                if np.hypot(o.x - c.x, o.y - c.y) <= radio[i] + radio[j]]

    vec = [vecinos(i) for i in range(len(campos))]
    n_solapes = sum(1 for i in range(len(campos)) for j in vec[i] if j > i)

    # 1) posición de cada partícula sobre el disco, según el campo que la vio
    for f in particulas:
        c = campos[idx[f["campo"]]]
        f["_xy"] = c.a_mm(f["cx_px"], f["cy_px"])
        f["fuera_de_su_zona"] = False
    # 2) gemelas: la misma partícula vista entera en dos campos vecinos (posiciones casi iguales y
    #    tamaños parecidos). Se decide el dueño una sola vez por grupo, con la posición promedio,
    #    para que dos campos no se "regalen" mutuamente la partícula por un pequeño error de posición.
    enteras = [f for f in particulas if not f.get("toca_borde_campo")]
    por_campo = {}
    for k, f in enumerate(enteras):
        por_campo.setdefault(idx[f["campo"]], []).append(k)
    padre = list(range(len(enteras)))

    def raiz(k):
        while padre[k] != k:
            padre[k] = padre[padre[k]]
            k = padre[k]
        return k
    for i in range(len(campos)):
        for j in vec[i]:
            if j <= i:
                continue
            for a in por_campo.get(i, []):
                fa = enteras[a]
                la = fa.get("largo_um") or 0.0
                tol = min(max(0.04, 0.3 * la / 1000), 0.3)
                for b in por_campo.get(j, []):
                    fb = enteras[b]
                    lb = fb.get("largo_um") or 0.0
                    if la and lb and not (0.5 <= la / lb <= 2.0):
                        continue
                    if np.hypot(fa["_xy"][0] - fb["_xy"][0], fa["_xy"][1] - fb["_xy"][1]) <= tol:
                        padre[raiz(a)] = raiz(b)
    grupos = {}
    for k in range(len(enteras)):
        grupos.setdefault(raiz(k), []).append(k)
    for miembros in grupos.values():
        if len(miembros) < 2:
            continue
        x = float(np.mean([enteras[k]["_xy"][0] for k in miembros]))
        y = float(np.mean([enteras[k]["_xy"][1] for k in miembros]))
        def dist(k):
            c = campos[idx[enteras[k]["campo"]]]
            return ((x - c.x) ** 2 + (y - c.y) ** 2, idx[enteras[k]["campo"]])
        dueno = min(miembros, key=dist)
        for k in miembros:
            enteras[k]["fuera_de_su_zona"] = k != dueno
    for f in particulas:
        f.pop("_xy", None)

    _agrupar_piezas(campos, idx, particulas)

    areas = {}
    for i, c in enumerate(campos):
        hs, ws = c.mask_s.shape
        gy, gx = np.mgrid[0:hs, 0:ws]
        sel = c.mask_s
        px = (gx[sel] + 0.5) * ESCALA
        py = (gy[sel] + 0.5) * ESCALA
        xs, ys = c.a_mm(px, py)
        propio = _dueno(campos, xs, ys, vec[i]) == i
        areas[c.nombre] = float(propio.sum()) * (ESCALA * c.um_px / 1000) ** 2
    return areas, n_solapes


def _caja_mm(c, f, holgura_mm=0.01):
    x0, y0, x1, y1 = f["bbox_px"]
    ax, ay = c.a_mm(x0, y0)
    bx, by = c.a_mm(x1, y1)
    return (min(ax, bx) - holgura_mm, min(ay, by) - holgura_mm, max(ax, bx) + holgura_mm, max(ay, by) + holgura_mm)


def _se_tocan(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _agrupar_piezas(campos, idx, particulas):
    """Objetos más largos que el solape (fibras largas): ningún campo los ve enteros, así que en
    cada campo aparecen cortados por el borde de la foto. Los trozos de campos distintos cuyas cajas
    se tocan sobre el disco son el mismo objeto: se cuenta una sola vez (el trozo más grande), salvo
    que algún campo lo vea entero, en cuyo caso ya se contó ahí."""
    enteras = [_caja_mm(campos[idx[f["campo"]]], f) for f in particulas
               if not f.get("toca_borde_campo") and not f.get("fuera_de_su_zona")]
    trozos = [f for f in particulas if f.get("toca_borde_campo")]
    cajas = [_caja_mm(campos[idx[f["campo"]]], f) for f in trozos]
    padre = list(range(len(trozos)))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i
    for i in range(len(trozos)):
        for j in range(i + 1, len(trozos)):
            if trozos[i]["campo"] != trozos[j]["campo"] and _se_tocan(cajas[i], cajas[j]):
                padre[raiz(i)] = raiz(j)
    grupos = {}
    for i in range(len(trozos)):
        grupos.setdefault(raiz(i), []).append(i)
    for f in particulas:
        f["pieza_representante"] = False
    for miembros in grupos.values():
        if len(miembros) < 2:
            continue                           # un trozo solo: está en el borde exterior del mosaico
        if any(_se_tocan(cajas[i], e) for i in miembros for e in enteras):
            continue
        mejor = max(miembros, key=lambda i: trozos[i].get("area_um2") or 0)
        trozos[mejor]["pieza_representante"] = True
