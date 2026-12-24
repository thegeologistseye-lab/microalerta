# Ilustraciones 3D de «Arma el dispositivo» (Blender como módulo de Python: pip install bpy).
# uso: python escena.py <eco|full|pieza:NOMBRE> <salida.png> [ancho] [muestras]
# Las de la app: 1080 px y 128 muestras las dos escenas; 264 px y 96 muestras cada pieza (pz_NOMBRE.png). Después, webp.py.
# Junto a cada PNG queda un .json con el lugar de cada pieza en la imagen (0 a 1): de ahí salen los números de los pasos.
# Medidas en centímetros. x: hacia el brazo del microscopio, y: hacia atrás, z: arriba.
import bpy, math, sys, json, random
from mathutils import Vector, Matrix
from bpy_extras.object_utils import world_to_camera_view

V = Vector
MODO, SALIDA = sys.argv[1], sys.argv[2]
ANCHO = int(sys.argv[3]) if len(sys.argv) > 3 else 540
MUESTRAS = int(sys.argv[4]) if len(sys.argv) > 4 else 24
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
COL = S.collection


# ---------- materiales ----------
def mat(n, c, ro=.4, me=0., **k):
    m = bpy.data.materials.get(n)
    if m:
        return m
    m = bpy.data.materials.new(n)
    m.use_nodes = True
    b = next(x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED")
    if isinstance(c, str):
        c = [((int(c[i:i + 2], 16) / 255 + .055) / 1.055) ** 2.4 if int(c[i:i + 2], 16) > 10 else int(c[i:i + 2], 16) / 255 / 12.92 for i in (1, 3, 5)]
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Roughness"].default_value = ro
    b.inputs["Metallic"].default_value = me
    if k.get("coat"):
        b.inputs["Coat Weight"].default_value = k["coat"]
        b.inputs["Coat Roughness"].default_value = .12
    if k.get("trans"):
        b.inputs["Transmission Weight"].default_value = k["trans"]
        b.inputs["IOR"].default_value = k.get("ior", 1.45)
    if k.get("alfa") is not None:
        b.inputs["Alpha"].default_value = k["alfa"]
    if k.get("emi"):
        b.inputs["Emission Color"].default_value = (*c, 1)
        b.inputs["Emission Strength"].default_value = k["emi"]
    return m


BLANCO = lambda: mat("blanco", "#eceff2", .32, coat=.5)
GRIS = lambda: mat("gris", "#8b95a3", .38, coat=.2)
NEGRO = lambda: mat("negro", "#1b1f26", .42)
GOMA = lambda: mat("goma", "#14171c", .75)
METAL = lambda: mat("metal", "#c9cdd2", .22, 1)
ALU = lambda: mat("alu", "#d5d8dc", .34, 1)
LATON = lambda: mat("laton", "#d9b25f", .28, 1)
VIDRIO = lambda: mat("vidrio", "#eaf6fb", .02, trans=1, alfa=.55)
NARANJO = lambda: mat("naranjo", "#ff7a12", .18, alfa=.78, coat=.6)
IMPRESO = lambda: mat("impreso", "#e8772e", .55)
PAPEL = lambda: mat("papel", "#fbfaf6", .8)
AZULP = lambda: mat("azulp", "#2f6fd6", .4)
PCB_V = lambda: mat("pcbv", "#1f7a4d", .4, coat=.3)
PCB_A = lambda: mat("pcba", "#1d5fa8", .4, coat=.3)
PCB_R = lambda: mat("pcbr", "#b9342f", .4, coat=.3)
ORO = lambda: mat("oro", "#e0b64a", .3, 1)


# ---------- formas ----------
def pon(o, m, suave=True):
    o.data.materials.append(m)
    if suave:
        bpy.context.view_layer.objects.active = o
        o.select_set(True)
        bpy.ops.object.shade_smooth_by_angle(angle=.7)
        o.select_set(False)
    return o


def bisel(o, w, seg=3, ang=.6):
    if w:
        b = o.modifiers.new("b", "BEVEL")
        b.width, b.segments, b.limit_method, b.angle_limit = w, seg, "ANGLE", ang
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.modifier_apply(modifier="b")
    return o


def caja(t, p, m, r=.08, rot=None, seg=3):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0))
    o = bpy.context.object
    o.data.transform(Matrix.Diagonal((*t, 1)))
    bisel(o, min(r, min(t) * .49), seg)
    o.matrix_world = Matrix.Translation(p) @ (rot if rot is not None else Matrix())
    return pon(o, m)


def eje(d):  # matriz que lleva z a la dirección d
    return V(d).normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()


def cil(r, h, p, m, d=(0, 0, 1), r2=None, bis=.05, n=72):
    """cilindro (o cono) con la base en p y creciendo hacia d"""
    bpy.ops.mesh.primitive_cone_add(vertices=n, radius1=r, radius2=r if r2 is None else r2, depth=h, location=(0, 0, 0))
    o = bpy.context.object
    o.data.transform(Matrix.Translation((0, 0, h / 2)))
    bisel(o, min(bis, h * .4, r * .4), 2, 1.)
    o.matrix_world = Matrix.Translation(p) @ eje(d)
    return pon(o, m)


def tubo(r, ri, h, p, m, d=(0, 0, 1), n=72):
    """anillo de pared recta"""
    v = [(q * math.cos(2 * math.pi * i / n), q * math.sin(2 * math.pi * i / n), z) for q, z in ((r, 0), (r, h), (ri, h), (ri, 0)) for i in range(n)]
    me = bpy.data.meshes.new("t")
    me.from_pydata(v, [], [(k * n + i, k * n + (i + 1) % n, (k + 1) % 4 * n + (i + 1) % n, (k + 1) % 4 * n + i) for k in range(4) for i in range(n)])
    o = bpy.data.objects.new("t", me)
    COL.objects.link(o)
    bisel(o, .06, 2, 1.)
    o.matrix_world = Matrix.Translation(p) @ eje(d)
    return pon(o, m)


def cable(pts, g, m):
    c = bpy.data.curves.new("c", "CURVE")
    c.dimensions, c.bevel_depth, c.bevel_resolution, c.resolution_u, c.use_fill_caps = "3D", g, 4, 14, True
    s = c.splines.new("NURBS")
    s.points.add(len(pts) - 1)
    for a, b in zip(s.points, pts):
        a.co = (*b, 1)
    s.use_endpoint_u, s.order_u = True, min(4, len(pts))
    o = bpy.data.objects.new("cable", c)
    COL.objects.link(o)
    o.data.materials.append(m)
    return o


def perfil(xy, alto, p, m, r=.2, rot=None, seg=3):
    """polígono xy extruido en z"""
    me = bpy.data.meshes.new("p")
    n = len(xy)
    me.from_pydata([(x, y, 0) for x, y in xy] + [(x, y, alto) for x, y in xy], [],
                   [tuple(range(n))[::-1], tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)])
    o = bpy.data.objects.new("p", me)
    COL.objects.link(o)
    bisel(o, r, seg, .9)
    o.matrix_world = Matrix.Translation(p) @ (rot if rot is not None else Matrix())
    return pon(o, m)


def redondo(w, h, r, n=8):
    q = []
    for cx, cy, a in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        q += [(cx + r * math.cos(math.radians(a + 90 * i / n)), cy + r * math.sin(math.radians(a + 90 * i / n))) for i in range(n + 1)]
    return q


def engranaje(z, mod, alto, p, m, d=(0, 0, 1), giro=0.):
    """dientes trapezoidales, módulo en cm"""
    rp, q = z * mod / 2, []
    for i in range(z):
        a = 2 * math.pi * i / z + giro
        for f, r in ((-.27, rp - 1.2 * mod), (-.15, rp + mod * .95), (.15, rp + mod * .95), (.27, rp - 1.2 * mod)):
            t = a + f * 2 * math.pi / z
            q.append((r * math.cos(t), r * math.sin(t)))
    return perfil(q, alto, p, m, .02, eje(d), 2)


def textura(n, w, h, f):
    """imagen procedural: f(px, w, h) llena una lista RGBA lineal"""
    im = bpy.data.images.new(n, w, h, alpha=False)
    px = [0.] * (w * h * 4)
    f(px, w, h)
    im.pixels.foreach_set(px)
    im.update()
    return im


def plano(w, h, rot4, im, emi=1.6):
    me = bpy.data.meshes.new("pl")
    me.from_pydata([(-w / 2, -h / 2, 0), (w / 2, -h / 2, 0), (w / 2, h / 2, 0), (-w / 2, h / 2, 0)], [], [(0, 1, 2, 3)])
    u = me.uv_layers.new()
    for i, c in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        u.data[i].uv = c
    o = bpy.data.objects.new("pl", me)
    COL.objects.link(o)
    o.matrix_world = rot4
    m = bpy.data.materials.new("pantalla")
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    i, e, s = t.nodes.new("ShaderNodeTexImage"), t.nodes.new("ShaderNodeEmission"), t.nodes.new("ShaderNodeOutputMaterial")
    i.image = im
    e.inputs[1].default_value = emi
    t.links.new(i.outputs[0], e.inputs[0])
    t.links.new(e.outputs[0], s.inputs[0])
    o.data.materials.append(m)
    return o


# ---------- piezas ----------
random.seed(7)
PUNTOS = {}  # nombre -> posición 3D, para poner los números encima en la app


def foto_campo(px, w, h):
    """lo que ve el celular con la luz azul: fondo oscuro, partículas que brillan (ilustración)"""
    R = random.Random(12)
    cx, cy, r = w / 2, h * .5, w * .43
    ps = [(cx + R.uniform(-.8, .8) * r, cy + R.uniform(-.8, .8) * r, R.uniform(3, 8) * w / 300) for _ in range(20)]
    fb = []
    for _ in range(6):
        a, x, y = R.uniform(0, 6.28), cx + R.uniform(-.55, .55) * r, cy + R.uniform(-.55, .55) * r
        cv = R.uniform(-.05, .05)
        for k in range(60):
            fb.append((x, y))
            a += cv * .4 + R.uniform(-.06, .06)
            x += math.cos(a) * w / 220
            y += math.sin(a) * w / 220
    g = [[0.] * w for _ in range(h)]
    for x, y, s in ps + [(x, y, 2.1 * w / 300) for x, y in fb]:
        for j in range(max(0, int(y - 4 * s)), min(h, int(y + 4 * s))):
            for i in range(max(0, int(x - 4 * s)), min(w, int(x + 4 * s))):
                d = ((i - x) ** 2 + (j - y) ** 2) / (s * s)
                g[j][i] = max(g[j][i], math.exp(-d) + .22 * math.exp(-d / 5))
    for j in range(h):
        for i in range(w):
            k = (j * w + i) * 4
            d = math.hypot(i - cx, j - cy) / r
            f = max(0, min(1, (1 - d) * 40))
            b = (.30, .055, .012)
            q = (1., .34, .045)
            for c in range(3):
                px[k + c] = f * (b[c] * (1.1 - .55 * d * d) + q[c] * g[j][i] * 1.3) + (1 - f) * .006
            px[k + 3] = 1


def celular(o, d, up):
    """o: punto del lente sobre el eje; d: normal (hacia la pantalla); up: lado de la cámara"""
    d, up = V(d).normalized(), V(up).normalized()
    s = up.cross(d)
    rot = Matrix((s, up, d)).transposed().to_4x4()
    c = V(o) - up * 6.1 + d * .02
    perfil(redondo(7.4, 15.6, 1.1), .82, c, mat("cel", "#23272f", .3, .3, coat=.6), .16, rot, 4)
    t = Matrix.Translation(c + d * .835) @ rot
    im = textura("campo", 300, 640, foto_campo)
    plano(6.9, 15.1, t, im, 1.5)
    perfil(redondo(7.4, 15.6, 1.1), .03, c + d * .83, mat("vid", "#ffffff", .05, alfa=.06, coat=1), 0, rot)
    return c, rot


def soporte(e, d, up, n=None):
    """abrazadera del ocular + placa con las mordazas del celular"""
    d, up = V(d).normalized(), V(up).normalized()
    s = up.cross(d)
    rot = Matrix((s, up, d)).transposed().to_4x4()
    n = n or mat("sop", "#2c3440", .45)
    tubo(2.25, 1.62, 1.5, V(e) - d * 1.35, n, d)
    cil(.32, 1.3, V(e) - d * .6 + s * 2.1, METAL(), s)
    cil(.62, .55, V(e) - d * .6 + s * 3.2, n, s, bis=.12, n=14)
    c = V(e) - up * 3.2
    perfil(redondo(8.3, 8.4, .8), .42, c + d * .12, n, .12, rot)
    for q in (-1, 1):
        caja((.55, 5.2, 1.7), c + s * q * 4.1 + d * .85, n, .15, rot)


def led(p, a, colores, lamina=True):
    """LED de potencia en estrella de aluminio sobre una lámina, mirando hacia a"""
    d = (V(a) - V(p)).normalized()
    R4 = eje(d)
    f = lambda x, y, z: V(p) + (R4.to_3x3() @ V((x, y, z)))
    n = len(colores)
    if lamina:
        caja((3.4, 2.2 + 2.4 * n, .12), f(0, 1.2 * (n - 1), -.16), ALU(), .05, R4)
    for k, color in enumerate(colores):
        q = 2.4 * k
        perfil([(1.05 * math.cos(math.radians(60 * i + 30)), 1.05 * math.sin(math.radians(60 * i + 30))) for i in range(6)], .16, f(0, q, -.1), mat("estrella", "#f2f4f5", .5), .05, R4)
        cil(.42, .12, f(0, q, .06), mat("ledb", "#dfe3e6", .5), d)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=.34)
        o = bpy.context.object
        o.matrix_world = Matrix.Translation(f(0, q, .17)) @ R4
        pon(o, mat("led" + color, color, .1, emi=9 if k == 0 and lamina else 1.2))
        for x, y in ((.72, .1), (-.72, -.1)):
            cil(.12, .03, f(x, q + y, .06), ORO(), d)
    return f


def haz(p, a, r0, r1, color, alfa):
    """cono de luz tenue"""
    p, a = V(p), V(a)
    bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=r0, radius2=r1, depth=(a - p).length, end_fill_type="NOTHING")
    o = bpy.context.object
    o.data.transform(Matrix.Translation((0, 0, (a - p).length / 2)))
    o.matrix_world = Matrix.Translation(p) @ eje(a - p)
    m = bpy.data.materials.new("haz")
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    e, tr, mx, s, lw = (t.nodes.new(k) for k in ("ShaderNodeEmission", "ShaderNodeBsdfTransparent", "ShaderNodeMixShader", "ShaderNodeOutputMaterial", "ShaderNodeLayerWeight"))
    e.inputs[0].default_value = (*color, 1)
    e.inputs[1].default_value = 1.5
    ma = t.nodes.new("ShaderNodeMath")
    ma.operation = "MULTIPLY_ADD"
    lw.inputs[0].default_value = .35
    t.links.new(lw.outputs[1], ma.inputs[0])
    ma.inputs[1].default_value, ma.inputs[2].default_value = -alfa, alfa
    t.links.new(ma.outputs[0], mx.inputs[0])
    t.links.new(tr.outputs[0], mx.inputs[1])
    t.links.new(e.outputs[0], mx.inputs[2])
    t.links.new(mx.outputs[0], s.inputs[0])
    o.data.materials.append(m)
    o.visible_shadow = False
    return o


def resistencia(p, d, k=1.):
    d = V(d).normalized()
    caja((.95 * k, .95 * k, 2.3 * k), V(p), mat("ceram", "#e6dfcf", .7), .08, eje(d))
    for s in (-1, 1):
        cil(.05 * k, 1.1 * k, V(p) + d * s * 1.1 * k, METAL(), d * s)


def microscopio():
    b, g, n = BLANCO(), GRIS(), NEGRO()
    perfil(redondo(16, 13, 2.6), 3.2, (2.2, 0, 0), b, .55, seg=5)
    perfil(redondo(16.2, 13.2, 2.7), .5, (2.2, 0, 0), GOMA(), .1)
    cil(2.7, .5, (0, 0, 3.2), n, bis=.12)
    cil(2.1, .7, (0, 0, 3.6), n, bis=.12)
    cil(1.75, .12, (0, 0, 4.26), mat("lampara", "#fff3d6", .2, emi=1.2))
    # brazo
    pts = [(10.2, 2.6), (10.5, 8), (10.3, 14), (9.4, 18.2), (7.2, 20.9), (3.5, 21.8), (-2, 21.9), (-2.6, 21.3), (-2.6, 19.9), (-2, 19.4), (2.8, 19.3), (5, 18), (6.2, 15), (6.5, 9), (6.2, 2.6)]
    fino = []
    for i in range(len(pts)):
        p0, p1, p2, p3 = (V((*pts[(i + k) % len(pts)], 0)) for k in (-1, 0, 1, 2))
        if i in (len(pts) - 1,):
            fino.append(pts[i])
            continue
        for t in (0, .25, .5, .75):
            q = .5 * ((2 * p1) + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)
            fino.append((q.x, q.y))
    perfil(fino, 4.4, (0, 2.2, 0), b, .45, Matrix.Rotation(math.pi / 2, 4, "X"), 4)
    # perillas de foco
    for s in (-1, 1):
        cil(2.25, 1.9, (8.3, 2.2 * s, 6.4), n, (0, s, 0), bis=.14, n=48)
        for i in range(24):
            a = i * math.pi / 12
            caja((.16, 1.5, .16), (8.3 + 2.25 * math.cos(a), 3.2 * s, 6.4 + 2.25 * math.sin(a)), n, .04, Matrix.Rotation(-a, 4, "Y"))
        cil(1.35, 1.2, (8.3, 4.1 * s, 6.4), g, (0, s, 0), bis=.12, n=48)
    # cabezal y tubo inclinado
    cil(3.1, 1.5, (0, 0, 21.7), b, bis=.18)
    d = V((-.707, 0, .707))
    caja((5, 4.7, 4.4), (-.2, 0, 24.6), b, .9, Matrix.Rotation(math.radians(-45), 4, "Y"), 5)
    o = V((0, 0, 24.2))
    cil(1.75, 5.4, o + d * 1.5, b, d, bis=.12)
    cil(1.95, .5, o + d * 6.5, METAL(), d, bis=.1)
    cil(1.5, 2.9, o + d * 7, n, d, bis=.1)
    # revólver y objetivos
    cil(2.7, .9, (.6, 0, 18.5), METAL(), bis=.12)
    cil(2.2, .6, (.6, 0, 18), g, bis=.1)
    ob = lambda p, q, l, c: (cil(1.05, l * .62, p, METAL(), q, bis=.06), cil(1.09, .16, V(p) + V(q).normalized() * l * .34, mat("an" + c, c, .4), q, bis=.02), cil(1.02, l * .38, V(p) + V(q).normalized() * l * .62, METAL(), q, r2=.55, bis=.05))
    ob((0, 0, 18.1), (0, 0, -1), 3.1, "#d23b32")
    ob((1.6, 1.2, 18.1), (.5, .42, -1), 3.7, "#e9c23c")
    ob((1.6, -1.2, 18.1), (.5, -.42, -1), 4.3, "#57a8dc")
    # platina, condensador y soporte
    caja((3.4, 4, 1.6), (5.2, 0, 10.2), g, .25)
    perfil(redondo(13.6, 14, .8), .75, (0, 0, 11), n, .14)
    cil(2, 2.3, (0, 0, 8.7), n, bis=.12)
    caja((9.6, 1.1, .42), (.6, 4.4, 11.95), g, .08)      # carro con vernier
    caja((8.4, .5, .03), (.6, 4.35, 12.18), PAPEL(), 0)
    for i in range(41):
        caja((.03, .34 if i % 5 == 0 else .2, .02), (-3.4 + i * .2, 4.42, 12.2), n, 0)
    caja((.5, 5, .3), (5, 2, 11.92), METAL(), .08)
    cil(.34, 5.6, (3.6, -5.6, 5.4), METAL())
    cil(1.2, 1.35, (3.6, -5.6, 7.7), n, bis=.12, n=40)
    cil(.95, 1.5, (3.6, -5.6, 5.8), n, bis=.12, n=40)
    # portaobjetos con el disco de papel
    caja((7.6, 2.6, .11), (.2, 0, 11.82), VIDRIO(), .02)
    cil(1.25, .05, (0, 0, 11.885), PAPEL(), bis=0)
    R = random.Random(5)
    for _ in range(26):
        a, r = R.uniform(0, 6.28), 1.05 * math.sqrt(R.random())
        cil(R.uniform(.02, .05), .02, (r * math.cos(a), r * math.sin(a), 11.935), mat("brillo", "#ff8a1f", .4, emi=5), bis=0, n=10)
    PUNTOS.update(foco=(8.3, -5.3, 6.4), disco=(0, 0, 12), perillas=(3.6, -6.6, 7.4), vernier=(-3.2, 4.3, 12.2))
    return o + d * 9.9, d


def regla(p, ang):
    R4 = Matrix.Rotation(math.radians(ang), 4, "Z")
    caja((15.5, 2.8, .16), V(p) + V((0, 0, .09)), mat("regla", "#dcecf5", .08, alfa=.5, coat=.8), .06, R4)
    for i in range(141):
        l = .95 if i % 10 == 0 else .7 if i % 5 == 0 else .42
        q = R4 @ V((-7 + i * .1, 1.38 - l / 2, .18))
        caja((.022, l, .01), V(p) + q, NEGRO(), 0, R4)


def motor(p, d, giro=0.):
    """28BYJ-48: cuerpo de 28 x 19 mm, eje descentrado 8 mm. p: centro de la cara del eje, d: hacia donde sale"""
    d = V(d).normalized()
    R4 = eje(d) @ Matrix.Rotation(giro, 4, "Z")
    f = lambda x, y, z: V(p) + R4.to_3x3() @ V((x, y, z))
    cil(1.4, 1.9, f(0, 0, -1.9), METAL(), d, bis=.12)
    caja((1.75, .75, 1.6), f(0, 1.45, -.95), AZULP(), .1, R4)
    perfil(redondo(4.2, .7, .34), .09, f(0, 0, -.12), METAL(), .02, R4)
    for x in (-1.75, 1.75):
        cil(.2, .12, f(x, 0, -.13), NEGRO(), d, bis=0, n=24)
    cil(.45, .15, f(0, -.8, 0), METAL(), d, bis=.03)
    cil(.25, 1, f(0, -.8, 0), LATON(), d, bis=.03)
    return f(0, -.8, 0), f


def cinta5(a, b, cont, g=.055, sep=.13, cols=("#e0662a", "#e9c23c", "#e78aa8", "#3d6fd6", "#c9352c")):
    """mazo de cinco cables del motor"""
    a, b = V(a), V(b)
    for i, c in enumerate(cols):
        o = V((sep * (i - 2), 0, 0))
        cable([a + o * .5] + [V(q) + o for q in cont] + [b + o], g, mat("cb" + c, c, .5))


def placa(t, p, m, ang=0):
    R4 = Matrix.Rotation(math.radians(ang), 4, "Z")
    caja((t[0], t[1], .16), V(p) + V((0, 0, .5)), m, .03, R4)
    for x in (-1, 1):
        for y in (-1, 1):
            q = R4 @ V((x * (t[0] / 2 - .28), y * (t[1] / 2 - .28), 0))
            cil(.13, .42, V(p) + q, LATON(), bis=0, n=6)
    return lambda x, y, z=.58: V(p) + (R4 @ V((x, y, z))), R4


def nano(p, ang=0):
    f, R4 = placa((4.5, 1.8), p, PCB_A(), ang)
    n = NEGRO()
    caja((.8, .8, .12), f(.1, 0, .64), n, .02, R4 @ Matrix.Rotation(math.pi / 4, 4, "Z"))
    caja((.85, .9, .32), f(-2.1, 0, .72), METAL(), .06, R4)
    cil(.14, .1, f(-.95, 0, .6), METAL(), bis=0)
    for y in (-.76, .76):
        caja((3.9, .24, .1), f(.1, y, .62), n, .01, R4)
        for i in range(15):
            caja((.07, .07, .36), f(-1.68 + i * .254, y, .74), ORO(), 0, R4)
    caja((.12, .07, .05), f(1.5, .25, .62), mat("ledon", "#4be07a", .3, emi=6), 0, R4)
    return f


def uln(p, ang=0):
    f, R4 = placa((3.5, 3.2), p, PCB_V(), ang)
    caja((1.95, .7, .4), f(-.25, .2, .78), NEGRO(), .04, R4)
    for i in range(4):
        caja((.22, .13, .1), f(-1.05 + i * .42, -.95, .63), mat("ledr", "#ff4d3d", .3, emi=4 if i == 1 else .4), .02, R4)
    caja((1.5, .62, .62), f(-.1, 1.15, .86), mat("jst", "#f1ede2", .5), .05, R4)
    for i in range(6):
        caja((.07, .07, .7), f(1.35, -.65 + i * .254, .9), ORO(), 0, R4)
    return f


def mosfet(p, ang=0):
    f, R4 = placa((3.3, 2.4), p, PCB_R(), ang)
    caja((1.05, .45, .95), f(.35, -.5, 1.05), NEGRO(), .04, R4)
    caja((1.05, .14, 1.5), f(.35, -.22, 1.32), METAL(), .03, R4)
    for x in (-1.15,):
        caja((.8, 1.7, .85), f(x, 0, 1), mat("borne", "#2f7fd0", .45), .05, R4)
        for y in (-.45, .45):
            cil(.17, .04, f(x, y, 1.42), METAL(), bis=0, n=20)
    for i in range(3):
        caja((.07, .07, .6), f(1.4, -.3 + i * .254, .86), ORO(), 0, R4)
    return f


def fuente(p, ang=0):
    R4 = Matrix.Rotation(math.radians(ang), 4, "Z")
    f = lambda x, y, z: V(p) + (R4 @ V((x, y, z)))
    caja((4.4, 6.6, 2.9), f(0, 0, 1.47), mat("fte", "#22262d", .5), .3, R4)
    caja((3.1, 4.2, .01), f(0, .3, 2.93), mat("etq", "#d9dee4", .6), 0, R4)
    for x in (-.65, .65):
        cil(.24, 1.7, f(x, 3.3, 1.5), METAL(), R4 @ V((0, 1, 0)), bis=.08)
    return f


# ---------- escenas ----------
def luz_azul(full):
    p, a = V((-4.6, 3.7, 17.2)), V((0, 0, 11.95))
    f = led(p, a, ["#2f6bff", "#fff4dc"] if full else ["#2f6bff"])
    haz(p + (a - p).normalized() * .4, a, .45, 1.45, (.10, .28, 1), .55)
    l = bpy.data.lights.new("azul", "SPOT")
    l.energy, l.color, l.spot_size, l.spot_blend, l.shadow_soft_size = 5200, (.08, .24, 1), .62, .6, .3
    o = bpy.data.objects.new("azul", l)
    o.matrix_world = Matrix.Translation(p + (a - p).normalized() * .7) @ (a - p).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    COL.objects.link(o)
    al = mat("alambre", "#9aa1aa", .35, 1)
    b = f(-1.4, 0, -.25)
    cable([(-9.4, 3.4, .6), (-9.6, 3.6, 6), (-9.6, 4, 13), (-9, 5.4, 18.4), b + V((-.9, .9, .9)), b], .17, al)
    caja((3, 2.6, 1.2), (-9.4, 3.4, .75), al, .2)
    rojo, ng = mat("rojo", "#cf2f2a", .5), mat("ng", "#1a1d22", .5)
    r = V((-14.2, -3.2, .55))
    cable([f(.72, .1, .1), f(1.3, .8, .9), (-8.9, 2.6, 15), (-9.9, 1.8, 6), (-10.2, .4, .7), r + V((3, .6, 0)), r + V((1.6, -.5, 0))], .09, rojo)
    resistencia(r, (1, -.32, 0), .85)
    fin = [r + V((-3, .9, -.3)), r + V((-4.4, -2.4, -.3)), (-16.4, -9.6, .3), PLACAS(5.9, -2.1, 1.5)] if full else [r + V((-3.6, 1.2, -.3)), r + V((-6, 3.2, -.3)), r + V((-11.6, 5.2, -.3))]
    cable([r + V((-1.6, .5, 0))] + fin, .09, rojo)
    fin = [(-13.4, -7.4, .25), (-14, -9.4, .3), PLACAS(5.9, -3, 1.5)] if full else [(-13, -5.6, .25), (-18, -5, .25), (-26, 1.4, .25)]
    cable([f(-.72, -.1, .1), f(-1.2, -1.2, .8), (-9.3, 2.2, 14), (-10.5, 1.2, 5), (-11, -1.6, .3)] + fin, .09, ng)
    PUNTOS.update(led=f(0, 0, 0), haz=p.lerp(a, .55), resistencia=r)


def comun(full=False):
    e, d = microscopio()
    up = V((.707, 0, .707))
    soporte(e, d, up)
    caja((9.6, 5.6, .05), V(e) + V((0, -2.6, 0)) - up * 1.2 + d * .06, NARANJO(), .01, Matrix((V((0, -1, 0)), up, d)).transposed().to_4x4())
    celular(V(e) + d * .6, d, up)
    luz_azul(full)
    caja((11, .12, 7.6), (-2.4, 7.5, 15.4), mat("cartulina", "#16181c", .95), .02)
    PUNTOS.update(soporte=V(e) - d * .6 + V((0, -3.4, 0)), filtro=V(e) + V((0, -6.3, 0)) - up * 1.2, celular=V(e) + d * 1.4 - up * 6.5)


BASE_P, BASE_A = V((-5.6, -16.4, 0)), -39
PLACAS = lambda x, y, z=0.: BASE_P + (Matrix.Rotation(math.radians(BASE_A), 4, "Z") @ V((x, y, z)))


def motores():
    k, i, w = V((3.6, -5.6, 0)), IMPRESO(), mat("impreso2", "#f3f0ea", .5)
    sop = mat("impreso3", "#5b6675", .55)
    r = 3.47
    for z, nm, a, poste in ((7.75, "y", 158, (-2.4, -6.7)), (5.85, "x", -62, (7.1, -8.4))):
        u = V((math.cos(math.radians(a)), math.sin(math.radians(a)), 0))
        engranaje(36, .1445, 1.1, k + V((0, 0, z)), i)
        q = k + u * r + V((0, 0, z))
        engranaje(12, .1445, 1.1, q, w)
        giro = math.atan2(u.y, u.x) - math.pi / 2
        _, f = motor(q + u * .8 + V((0, 0, -.45)), (0, 0, 1), giro)
        # soporte: placa bajo el engranaje chico, poste y mordaza en el borde de la platina
        c, p = q + u * .8, V((*poste, 0))
        m = (V((c.x, c.y, 0)) + p) / 2
        v = p - V((c.x, c.y, 0))
        perfil(redondo(v.length + 1.5, 1.5, .7), .3, m + V((0, 0, z - .44)), sop, .06, Matrix.Rotation(math.atan2(v.y, v.x), 4, "Z"))
        perfil(redondo(4.5, 1.05, .5), .3, V((c.x, c.y, z - .44)), sop, .06, Matrix.Rotation(giro, 4, "Z"))
        cil(.62, 11.2 - z, p + V((0, 0, z - .2)), sop, bis=.05)
        b = V((min(max(p.x, -6), 6.2), -6.9, 0))
        perfil(redondo(1.9, 1.9, .4), 1.5, (p + b) / 2 + V((0, 0, 10.7)), sop, .12)
        cil(.4, .5, (p + b) / 2 + V((0, 0, 12.2)), METAL(), bis=.06, n=6)
        PUNTOS["motor_" + nm] = f(0, 0, -1)
        s = f(0, 2, -1.4)
        cinta5(s, PLACAS(-5.6 if nm == "y" else -1.4, 3.35, 1.3), ([s + V((-1.6, -1.6, .2)), V((-2.6, -8.2, 5.4)), V((-3, -9.2, 1.2))] if nm == "y" else [s + V((0, 0, -1.6)) + u * .9, V((s.x, s.y - 2.2, .4)) + u * 1.5]) + [PLACAS(-5.6 if nm == "y" else -1.4, 5.4, .5)])
    PUNTOS["engranajes"] = k + V((-.6, -2.7, 8.3))


def tarjetas():
    A = BASE_A
    perfil(redondo(18.4, 10.6, .8), .35, PLACAS(0, 0, 0), mat("mdf", "#d9c3a0", .75), .06, Matrix.Rotation(math.radians(A), 4, "Z"))
    uy, ux = uln(PLACAS(-5.6, 2.2, .35), A), uln(PLACAS(-1.4, 2.2, .35), A)
    n = nano(PLACAS(-3.6, -2.9, .35), A + 180)
    ma, mb = mosfet(PLACAS(3.1, -2.6, .35), A + 180), mosfet(PLACAS(7, -2.6, .35), A + 180)
    fuente(PLACAS(5.4, 2, .35), A + 90)
    R = random.Random(3)
    cs = ["#e9c23c", "#3d8f5a", "#3d6fd6", "#f0f0ec", "#8d5bbd", "#e07a2a", "#d8d8d4", "#3aa0a8"]
    for j in range(8):   # D2–D9 hacia los ULN2003
        a = n(1.4 - j * .254, .76, 1.)
        b = (uy if j < 4 else ux)(1.35, -.65 + (j % 4) * .254, 1.25)
        cable([a, a + V((0, 0, .9)), (a + b) / 2 + V((R.uniform(-.3, .3), R.uniform(-.3, .3), 1.9)), b + V((0, 0, .9)), b], .05, mat("j" + cs[j], cs[j], .5))
    for m, c in ((ma, "#3d6fd6"), (mb, "#e9c23c")):
        a, b = n(-1.4, .76 if m is ma else -.76, 1.), m(1.4, -.3, 1.1)
        cable([a, a + V((0, 0, .8)), (a + b) / 2 + V((0, 0, 1.5)), b + V((0, 0, .8)), b], .05, mat("j" + c, c, .5))
    # alimentación: rojo y negro a las cuatro tarjetas
    for m, x, y, z in ((uy, .9, -.95, 1.), (ux, .9, -.95, 1.), (ma, 1.4, .2, 1.1), (mb, 1.4, .2, 1.1)):
        for q, c in ((0, "#cf2f2a"), (.22, "#1a1d22")):
            a, b = PLACAS(2.4 + q, 1.4 + q, 1.9), m(x + q, y, z)
            cable([a, a + V((-.3, 0, .6)), (a + b) / 2 + V((q, 0, 1.6)), b + V((0, 0, .7)), b], .06, mat("al" + c, c, .5))
    u = n(-2.5, 0, .75)
    cable([u, PLACAS(-.6, -4.6, .9), PLACAS(2, -6.6, .25), PLACAS(9, -7.2, .25), PLACAS(20, -5.4, .25)], .2, mat("usb", "#2a2f37", .6))
    PUNTOS.update(tarjetas=uy(0, .3, 1.1), nano=n(0, 0, .8), usb=PLACAS(5.2, -6.9, .4), fuente=PLACAS(5.4, 2, 3.2))


if __name__ == "__main__" and not MODO.startswith("pieza:"):
    comun(MODO == "full")
    if MODO == "eco":
        regla((-5.8, -9.4, 0), -14)
        PUNTOS["regla"] = V((-5.8, -9.4, .3))


# ---------- luz, cámara y salida ----------
def area(p, a, w, e, c=(1, 1, 1)):
    l = bpy.data.lights.new("a", "AREA")
    l.shape, l.size, l.energy, l.color = "DISK", w, e, c
    o = bpy.data.objects.new("a", l)
    o.matrix_world = Matrix.Translation(p) @ (V(a) - V(p)).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    COL.objects.link(o)


def terminar(cam, mira, lente, prop, mundo=.55):
    w = bpy.data.worlds.new("w")
    S.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (.86, .92, 1, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = mundo
    bpy.ops.mesh.primitive_plane_add(size=400)
    bpy.context.object.is_shadow_catcher = True
    c = bpy.data.cameras.new("c")
    c.lens = lente
    o = bpy.data.objects.new("c", c)
    o.matrix_world = Matrix.Translation(cam) @ (V(mira) - V(cam)).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    COL.objects.link(o)
    S.camera = o
    r = S.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y, r.resolution_percentage = ANCHO, int(ANCHO * prop), 100
    r.film_transparent = True
    S.cycles.samples, S.cycles.use_denoising, S.cycles.max_bounces, S.cycles.transparent_max_bounces = MUESTRAS, True, 6, 12
    S.cycles.caustics_reflective = S.cycles.caustics_refractive = False
    S.view_settings.view_transform = "AgX"
    S.view_settings.look = "AgX - Medium High Contrast"
    r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGBA"
    r.filepath = SALIDA
    bpy.context.view_layer.update()
    P = {k: [round(v, 4) for v in (lambda q: (q.x, 1 - q.y))(world_to_camera_view(S, o, V(p)))] for k, p in PUNTOS.items()}
    json.dump(P, open(SALIDA.rsplit(".", 1)[0] + ".json", "w"), indent=0)
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__" and MODO in ("eco", "full"):
    if MODO == "full":
        motores()
        tarjetas()
    area((-22, -26, 44), (0, 0, 12), 22, 26000, (1, .97, .92))
    area((30, -18, 30), (0, 0, 12), 18, 9000, (.86, .92, 1))
    area((6, 34, 34), (0, 0, 14), 16, 12000, (.95, .97, 1))
    if MODO == "eco":
        terminar((-43, -53, 34), (-4.6, 0, 15.4), 58, 1.0)
    else:
        terminar((-43, -53, 34), (-3.6, -2.4, 13.2), 51, 1.12)


# ---------- miniaturas de la lista de compras ----------
def pieza(n):
    ng, z = mat("ng", "#1a1d22", .5), V((0, 0, 0))
    lejos = 1.
    if n == "soporte":
        soporte((-.6, -.6, 1.9), (.18, .3, -.94), (.5, .8, .33), mat("sop3", "#66717f", .4, coat=.4)); lejos = .92
    elif n in ("led", "ledb"):
        led((0, 0, .3), (-.25, -.35, 3), ["#2f6bff" if n == "led" else "#fff4dc"], False); lejos = .25
        if n == "ledb":
            resistencia((2.3, -.4, .35), (1, .5, 0), .55); lejos = .36
    elif n == "gel":
        for i in range(2):
            caja((9, 11, .03), (i * 1.2, i * .8, .1 + i * .12), NARANJO(), .01, Matrix.Rotation(.25 + i * .22, 4, "Z"))
        lejos = 1.05
    elif n == "resistencia":
        resistencia((-1.6, -2.2, .6), (1, .35, 0), 1.)
        cil(3, 1.9, (2.6, 2, 0), mat("cinta", "#2b2f36", .35, coat=.4), bis=.1)
        cil(1.9, 1.95, (2.6, 2, .01), mat("carton", "#c9a877", .8), bis=.02)
        cable([(-6, 1, .2), (-3.6, 3.4, .2), (-2.4, .2, .2), (-4.8, -1.4, .2), (-6.6, 1.6, .2), (-3.6, 4.6, .2)], .19, mat("usb", "#2a2f37", .6))
        caja((1.9, 1.25, .5), (-2.7, 5.2, .3), METAL(), .06, Matrix.Rotation(.6, 4, "Z")); lejos = 1.1
    elif n == "alambre":
        caja((8, 10, .06), (1.4, 1.8, .06), mat("cartulina", "#16181c", .95), .01, Matrix.Rotation(.2, 4, "Z"))
        caja((5.4, 7, .1), (0, .4, .2), ALU(), .02, Matrix.Rotation(-.15, 4, "Z"))
        cable([(2.4 * math.cos(t * .5), -.6 + 2.4 * math.sin(t * .5), .5 + t * .028) for t in range(38)], .14, mat("alambre", "#9aa1aa", .3, 1)); lejos = 1.05
    elif n == "regla":
        regla((1.5, .8, 0), 26); lejos = .74
    elif n == "motor":
        for x, y, g in ((-2.8, 1.2, .5), (1.2, 2.6, .1)):
            motor((x, y, 1.95), (0, 0, 1), g)
        uln((.6, -2.2, 0), -18); lejos = .8
    elif n == "nano":
        nano((0, .3, 0), -28)
        cable([(-2, 1.4, .7), (-3.4, 2.2, .5), (-4.4, 3.6, .25), (-1, 4.6, .25), (3.6, 3.2, .25), (6, 4.6, .25)], .2, mat("usb", "#2a2f37", .6)); lejos = .56
    elif n == "mosfet":
        mosfet((-1.5, .9, 0), -24); mosfet((1.9, -1, 0), -24); lejos = .66
    elif n == "engranajes":
        engranaje(36, .1445, 1.1, (-.6, .3, 0), IMPRESO()); engranaje(12, .1445, 1.1, (2.55, -1.5, 0), mat("impreso2", "#f3f0ea", .5), giro=.1)
        cil(1.05, 1.5, (-.6, .3, 0), mat("sop2", "#c75f1f", .6), bis=.05); lejos = .72
    elif n == "fuente":
        fuente((0, .6, 0), 28)
        cable([(1.2, -3, 1.6), (2.6, -5, .6), (5, -3, .25), (6, 1, .25), (4.4, 4.4, .25)], .17, ng); lejos = 1.
    elif n == "cables":
        for i, c in enumerate(("#cf2f2a", "#e9c23c", "#3d8f5a", "#3d6fd6", "#f0f0ec", "#1a1d22")):
            cable([(-4.4 + i * .34, -3 + i * .1, .2), (-3 + i * .3, 0, .9), (-2.6 + i * .32, 2.6, .6), (-1 + i * .3, 4.4, .2)], .11, mat("w" + c, c, .5))
            cil(.13, .9, (-4.4 + i * .34, -3.9 + i * .1, .2), ng, (0, 1, 0), bis=.02, n=12)
        for x, y, a in ((2.2, -1.6, .4), (3.6, .6, 1.2), (1.8, 1.4, 2.2)):
            d = V((math.cos(a), math.sin(a), 0))
            cil(.28, .3, (x, y, .28), METAL(), d, bis=.04); cil(.15, 1.5, V((x, y, .28)) + d * .3, METAL(), d, bis=.02)
        cable([(1, -3.4, .1), (3, -4, .15), (4.8, -3, .2), (5.2, -1.4, .3)], .1, mat("amarra", "#e9ecef", .5)); lejos = .78
    PUNTOS.clear()
    area((-14, -18, 26), z, 14, 9000, (1, .97, .92)); area((20, -8, 16), z, 12, 2600, (.86, .92, 1)); area((2, 22, 18), z, 12, 3600)
    m = V((-1.4, -2.6, 1.4) if n == "soporte" else (0, 0, .5))
    terminar(m + V((-13, -20, 21)) * lejos, m, 70, 1., .6)


if __name__ == "__main__" and MODO.startswith("pieza:"):
    pieza(MODO[6:])
