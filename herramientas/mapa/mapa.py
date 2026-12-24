"""Genera el fondo del mapa (static/mapa) y los trazos de ríos y Ruta 5 que van en static/index.html.

Datos, todos de dominio público, en la carpeta <datos>:
  srtm/S25W067.tif … S31W072.tif   elevación SRTM GL1 de 30 m (NASA y USGS)
  ne_10m_roads.geojson, ne_10m_urban_areas.geojson   Natural Earth 1:10 M
Uso: gcc -O3 rios.c -o rios -lm && python mapa.py <datos> [salida]
Necesita numpy, opencv-python, tifffile e imagecodecs.
"""
import glob, json, logging, re, subprocess, sys, tempfile
from pathlib import Path
import cv2, numpy as np, tifffile

logging.disable(50)
DATOS, AQUI = Path(sys.argv[1]), Path(__file__).resolve().parent
SALIDA = Path(sys.argv[2]) if len(sys.argv) > 2 else AQUI.parents[1] / "static" / "mapa"
SALIDA.mkdir(parents=True, exist_ok=True)
KX, KY = 98.9, 111.3          # km por grado de longitud y latitud, igual que PJ() en la app
N, W, K = -24, -74, 1200      # esquina noroeste del mosaico y celdas por grado (3 segundos de arco)
REGION = (-73.4, -67.4, -24.4, -30.9)     # lon oeste, lon este, lat norte, lat sur
COPIAPO = (-70.66, -69.98, -27.05, -27.72)
geo = lambda n: [g for g in json.load(open(DATOS / n))["features"] if g["geometry"]]


def mosaico():
    M = np.zeros((7 * K, 7 * K), np.float32)
    for f in glob.glob(str(DATOS / "srtm" / "*.tif")):
        s, w = map(int, re.match(r"S(\d+)W(\d+)", Path(f).name).groups())
        a = tifffile.imread(f)[:3600, :3600].astype(np.float32)
        a[a < -100] = 0
        r, c = (N + s - 1) * K, (-w - W) * K
        if 0 <= r < 7 * K and 0 <= c < 7 * K:
            M[r:r + K, c:c + K] = a.reshape(K, 3, K, 3).mean((1, 3))
    return M


# ---------- ríos: relleno de hoyos y acumulación de cuenca (rios.c), y después río arriba desde la desembocadura ----------
LA0, LO0, R, C = -26.5, -71.7, 3960, 3360
km2 = .0081 * np.cos(np.radians(27.5))
ll = lambda i: (LA0 - (i // C + .5) / K, LO0 + (i % C + .5) / K)


def rios(z):
    with tempfile.TemporaryDirectory() as t:
        z.tofile(f"{t}/z")
        subprocess.run([AQUI / "rios", f"{t}/z", str(R), str(C), f"{t}/d", f"{t}/a"], check=True)
        baja, A = np.fromfile(f"{t}/d", np.int32), np.fromfile(f"{t}/a", np.float32).reshape(R, C)

    def sube(i, para):
        P, J = [i], []
        while True:
            r, c = divmod(P[-1], C)
            up = sorted(((A.flat[(r + a) * C + c + b] * km2, (r + a) * C + c + b) for a in (-1, 0, 1) for b in (-1, 0, 1)
                         if (a or b) and 0 <= r + a < R and 0 <= c + b < C and baja[(r + a) * C + c + b] == P[-1]), reverse=True)
            if len(up) > 1 and up[1][0] > 600:
                J.append((len(P), up[1][1]))           # junta de dos cauces grandes
            if not up or up[0][0] < para:
                return P, J
            P.append(up[0][1])

    def boca(la, lo):
        r, c = int((LA0 - la) * K), int((lo - LO0) * K)
        a, b = divmod(int(A[r - 3:r + 4, c - 3:c + 4].argmax()), 7)
        return (r - 3 + a) * C + c - 3 + b

    cop, j = sube(boca(-27.2958, -70.9358), 1200)
    cop = cop[:j[3][0]]                                # el Copiapó nace en Las Juntas (Jorquera con Pulido)
    hua, j = sube(boca(-28.4475, -71.2042), 1200)
    car = next(q for n, q in j if -28.85 < ll(hua[n - 1])[0] < -28.6)   # El Carmen se une en Alto del Carmen
    corta = lambda P: [i for i in P if ll(i)[0] > -29.05]
    return [cop, corta(hua), corta(sube(car, 700)[0])]


def simplifica(p, e=.17):      # Douglas-Peucker, e en km
    q = np.array([(lo * KX, -la * KY) for la, lo in p])
    k, pila = {0, len(q) - 1}, [(0, len(q) - 1)]
    while pila:
        a, b = pila.pop()
        if b <= a + 1:
            continue
        v, w = q[b] - q[a], q[a + 1:b] - q[a]
        L = np.hypot(*v)
        D = np.abs(v[0] * w[:, 1] - v[1] * w[:, 0]) / L if L > 1e-9 else np.hypot(w[:, 0], w[:, 1])
        i = int(D.argmax())
        if D[i] > e:
            k.add(i + a + 1)
            pila += [(a, i + a + 1), (i + a + 1, b)]
    return [p[i] for i in sorted(k)]


def trazo(p):                  # milésimas de grado: primer punto y después diferencias
    q, a, o = [], 0, 0
    for la, lo in p:
        i, j = round(la * 1000), round(lo * 1000)
        if not q or i != a or j != o:
            q += [i - a, j - o]
            a, o = i, j
    return " ".join(map(str, q))


def ruta5():
    T = [[(round(b, 5), round(a, 5)) for a, b in g["geometry"]["coordinates"]] for g in geo("ne_10m_roads.geojson")
         if g["geometry"]["type"] == "LineString" and g["properties"]["scalerank"] == 3]
    T = [t for t in T if all(-71.6 < lo < -69.9 and -31.2 < la < -24 for la, lo in t)]
    k, cad = lambda p: (round(p[0], 3), round(p[1], 3)), T.pop(max(range(len(T)), key=lambda i: len(T[i])))
    sigue = True
    while sigue:
        sigue = False
        for i, t in enumerate(T):
            for d in (t, t[::-1]):
                if k(d[0]) == k(cad[-1]):
                    cad, sigue = cad + d[1:], True
                elif k(d[-1]) == k(cad[0]):
                    cad, sigue = d[:-1] + cad, True
                if sigue:
                    break
            if sigue:
                T.pop(i)
                break
    return cad


# ---------- valle regado y manchas urbanas, por altura sobre el cauce ----------
def cerca_del_cauce(z, cel):
    m = np.ones((R, C), np.uint8)
    q = np.array(cel)
    m.flat[q] = 0
    D, lab = cv2.distanceTransformWithLabels(m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    t = np.zeros(lab.max() + 1, np.float32)
    t[lab.flat[q]] = z.flat[q]
    return z - t[lab], D * .0927 * .95


def valle_y_ciudad(z, S):
    v = np.zeros((R, C), np.float32)
    for n, P in enumerate(S):
        P = [i for i in P if (ll(i)[1] > -70.78 if n == 0 else ll(i)[0] > -28.92)]
        h, D = cerca_del_cauce(z, P)
        v = np.maximum(v, np.clip((26 - h) / 12, 0, 1) * np.clip((2.6 - D) / .7, 0, 1) * (z > 1))
    v = cv2.GaussianBlur(v, (0, 0), 1.6) * .62
    u = np.zeros((R, C), np.uint8)
    for g in geo("ne_10m_urban_areas.geojson"):
        if g["geometry"]["type"] == "Polygon":
            r = np.array(g["geometry"]["coordinates"][0])
            if -71.7 < r[:, 0].min() and r[:, 0].max() < -68.9 and -29.8 < r[:, 1].min() and r[:, 1].max() < -26.5:
                cv2.fillPoly(u, [np.round(np.c_[(r[:, 0] - LO0) * K, (LA0 - r[:, 1]) * K]).astype(np.int32)], 1)
    gy, gx = np.gradient(cv2.GaussianBlur(z, (0, 0), 1.2))
    plano = np.degrees(np.arctan(np.hypot(gx / 82., gy / 92.7))) < 4.2
    u = ((u > 0) & plano & (cerca_del_cauce(z, [i for P in S for i in P])[0] < 95)).astype(np.uint8)
    u = cv2.morphologyEx(cv2.morphologyEx(u, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    u = cv2.GaussianBlur(u.astype(np.float32), (0, 0), 1.8)
    return v * (1 - u), u


# ---------- pintura ----------
DIA = [(0, (238, 230, 212)), (250, (233, 219, 192)), (800, (226, 203, 168)), (1500, (216, 184, 146)), (2400, (202, 165, 132)), (3300, (188, 153, 130)), (4200, (181, 157, 143)), (4900, (196, 182, 174)), (5600, (224, 219, 215)), (6500, (248, 247, 246))]
NOCHE = [(0, (56, 66, 82)), (250, (60, 67, 81)), (800, (68, 68, 78)), (1500, (77, 70, 76)), (2400, (84, 74, 78)), (3300, (90, 81, 86)), (4200, (102, 95, 102)), (4900, (124, 119, 128)), (5600, (158, 156, 166)), (6500, (196, 196, 206))]
rampa = lambda z, st: np.stack([np.interp(z, [s[0] for s in st], [s[1][k] for s in st]) for k in range(3)], -1).astype(np.float32)


def pinta(z, px, py, exag, noche, verde, urbano, fondo):   # px, py: km por celda; exag: exageración vertical
    mar = z <= 0
    gy, gx = np.gradient(cv2.GaussianBlur(z, (0, 0), .7))
    gx, gy = gx / px / 1000 * exag, gy / py / 1000 * exag
    luz = lambda a: (np.sin(np.radians(42)) + np.cos(np.radians(42)) * (np.cos(np.radians(a)) * gy - np.sin(np.radians(a)) * gx)) / np.sqrt(1 + gx * gx + gy * gy)
    h = np.clip((.62 * luz(315) + .22 * luz(260) + .16 * luz(370)) / np.sin(np.radians(42)), 0, 1.7)
    c = rampa(z, NOCHE if noche else DIA)
    for m, f, col in ((verde, 1, ((170, 186, 132), (86, 104, 84))), (urbano, .72, ((200, 188, 178), (116, 110, 116)))):
        c = c * (1 - f * m[..., None]) + np.array(col[noche], np.float32) * f * m[..., None]
    c = c * ((.46 + (.62 if noche else .58) * h) * (1 - fondo * (.30 if noche else .34)))[..., None]
    c = c + np.clip(h - 1.04, 0, 1)[..., None] * np.array((40, 46, 62) if noche else (70, 62, 48), np.float32)
    d = cv2.GaussianBlur(cv2.distanceTransform(mar.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE), (0, 0), 7) * px
    agua = rampa(d, [(0, (36, 60, 82)), (9, (24, 44, 66)), (90, (16, 32, 52))] if noche else [(0, (168, 205, 214)), (9, (118, 170, 193)), (90, (84, 138, 170))])
    s = cv2.GaussianBlur(mar.astype(np.float32), (0, 0), .55)[..., None]
    return np.clip(c * (1 - s) + agua * s, 0, 255).astype(np.float32)


def guarda(c, tam, nombre, calidad, alfa=None):
    c = cv2.resize(c, tam, interpolation=cv2.INTER_AREA)
    g = c.mean(-1, keepdims=True)
    o = cv2.cvtColor(np.round(g + (c - g) * .8).astype(np.uint8), cv2.COLOR_RGB2BGR)      # un poco menos saturado: mandan los datos
    if alfa is not None:
        o = np.dstack([o, (alfa * 255).astype(np.uint8)])
    cv2.imwrite(str(SALIDA / nombre), o, [cv2.IMWRITE_WEBP_QUALITY, calidad])
    print(nombre, o.shape, (SALIDA / nombre).stat().st_size // 1024, "KB")


def region(M, v, u):
    lo0, lo1, la0, la1 = REGION
    w, h = int((lo1 - lo0) * KX / .42), int((la0 - la1) * KY / .42)
    a, b = int(round((N - la0) * K)), int(round((lo0 - W) * K))
    z = M[a:a + int(round((la0 - la1) * K)), b:b + int(round((lo1 - lo0) * K))]
    mar = cv2.resize((z <= 0).astype(np.float32), (2 * w, 2 * h), interpolation=cv2.INTER_AREA) > .5

    def capa(m):
        f = np.zeros(z.shape, np.float32)
        r, c = int((la0 - LA0) * K), int((LO0 - lo0) * K)
        f[r:r + R, c:c + C] = m
        return cv2.resize(f, (2 * w, 2 * h), interpolation=cv2.INTER_AREA)
    v, u = capa(v), capa(u)
    z = cv2.resize(z, (2 * w, 2 * h), interpolation=cv2.INTER_AREA)
    z[mar], z[~mar] = 0, np.maximum(z[~mar], .5)
    fondo = np.clip((cv2.GaussianBlur(z, (0, 0), 9) - z) / 330, 0, 1)
    for noche, n in enumerate(("dia", "noche")):
        guarda(pinta(z, (lo1 - lo0) * KX / z.shape[1], (la0 - la1) * KY / z.shape[0], 2.3, noche, v, u, fondo), (w, h), f"atacama-{n}.webp", 72)


def copiapo(v, u):             # a 30 m, con los bordes desvanecidos para que calce con la vista regional
    lo0, lo1, la0, la1 = COPIAPO
    q = np.hstack([tifffile.imread(DATOS / "srtm" / f"S28W0{o}.tif")[:3600, :3600].astype(np.float32) for o in (71, 70)])
    r0, r1, c0, c1 = int((-27 - la0) * 3600), int((-27 - la1) * 3600), int((lo0 + 71) * 3600), int((lo1 + 71) * 3600)
    z = np.maximum(q[r0:r1, c0:c1], .5)
    a, b = int((LA0 - la0) * K), int((lo0 - LO0) * K)
    v, u = (np.clip(cv2.resize(m[a:a + (r1 - r0) // 3, b:b + (c1 - c0) // 3], z.shape[::-1], interpolation=cv2.INTER_CUBIC), 0, 1) for m in (v, u))
    fondo = np.clip((cv2.GaussianBlur(z, (0, 0), 45) - z) / 330, 0, 1)
    w, h = int((lo1 - lo0) * KX / .052), int((la0 - la1) * KY / .052)
    y, x = np.mgrid[0:h, 0:w]
    e = np.clip(np.minimum.reduce([x, w - 1 - x, y, h - 1 - y]) / 110, 0, 1)
    for noche, n in enumerate(("dia", "noche")):
        guarda(pinta(z, (lo1 - lo0) * KX / z.shape[1], (la0 - la1) * KY / z.shape[0], 1.5, noche, v, u, fondo), (w, h), f"copiapo-{n}.webp", 66, e * e * (3 - 2 * e))


if __name__ == "__main__":
    M = mosaico()
    a, b = int((N - LA0) * K), int((LO0 - W) * K)
    z = M[a:a + R, b:b + C].copy()
    S = rios(z)
    print("RIOS =", json.dumps([trazo(simplifica([ll(i) for i in P])) for P in S]))
    print("R5 =", trazo(ruta5()))
    v, u = valle_y_ciudad(z, S)
    region(M, v, u)
    copiapo(v, u)
