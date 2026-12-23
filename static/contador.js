/* Contador de fibras de MicroAlerta: el mismo algoritmo de scan/microalerta_scan/fibras.py, para correr en el celular.
   Si cambia algo aquí, cambia allá: tests/test_contador.py compara los dos. Entrega fibras candidatas, no plástico confirmado.
   Se usa como Web Worker: recibe {rgba, w, h, modelo} y responde {fibras, campo, ms}. */
(function (raiz) {
"use strict";
const D = 1000, NA = 16, SIG = 1.4, ALTO = 5.5, BAJO = 2.8, MINIMO = 20, UMBRAL = .4, HUECO = 30;
const PASOS = [...Array(13)].map((_, i) => 2 * i - 12), PESOS = PASOS.map(k => Math.exp(-k * k / (2 * 5.5 ** 2)));
const VEC = [[0, 1], [1, 0], [0, -1], [-1, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]];
const f32 = Math.fround, suma = a => a.reduce((s, v) => s + v, 0), media = a => suma(a) / a.length;
const desv = a => { const m = media(a); return Math.sqrt(media(a.map(v => (v - m) ** 2))); };
const redondo = v => { const r = Math.round(v); return Math.abs(v % 1) === .5 && r % 2 ? r - 1 : r; };      // .5 al par, como Python
function percentil(a, q) { const s = Float64Array.from(a).sort(), p = q / 100 * (s.length - 1), i = Math.floor(p); return i + 1 < s.length ? s[i] + (s[i + 1] - s[i]) * (p - i) : s[i]; }
const mediana = a => percentil(a, 50);

/* ---------- imagen ---------- */
/* Reduce por promedio de área (o amplía bilineal) el recorte [x0,x1)×[y0,y1) de una foto RGBA a W×H×3. */
function redimensionar(d, w, x0, y0, x1, y1, W, H) {
  const o = new Uint8Array(W * H * 3), sw = x1 - x0, sh = y1 - y0, fx = sw / W, fy = sh / H;
  const pesos = (n, f, s) => [...Array(n)].map((_, i) => {
    if (f <= 1) { const c = (i + .5) * f - .5, a = Math.floor(c), t = c - a; return [[Math.min(Math.max(a, 0), s - 1), 1 - t], [Math.min(Math.max(a + 1, 0), s - 1), t]]; }
    const a = i * f, b = Math.min((i + 1) * f, s), r = [];
    for (let k = Math.floor(a); k < Math.ceil(b - 1e-9); k++) r.push([k, (Math.min(k + 1, b) - Math.max(k, a)) / (b - a)]);
    return r;
  });
  const px = pesos(W, fx, sw), py = pesos(H, fy, sh), fila = new Float32Array(W * 3), cache = new Map();
  const reducir = k => {
    let r = cache.get(k); if (r) return r;
    r = new Float32Array(W * 3);
    for (let x = 0; x < W; x++) for (const [j, p] of px[x]) { const i = ((y0 + k) * w + x0 + j) * 4; r[3 * x] += d[i] * p; r[3 * x + 1] += d[i + 1] * p; r[3 * x + 2] += d[i + 2] * p; }
    cache.set(k, r); return r;
  };
  for (let y = 0; y < H; y++) {
    fila.fill(0);
    for (const [k, p] of py[y]) { const r = reducir(k); for (let i = 0; i < fila.length; i++) fila[i] += r[i] * p; }
    for (const k of cache.keys()) if (k < py[y][0][0]) cache.delete(k);
    for (let i = 0; i < fila.length; i++) o[y * W * 3 + i] = redondo(fila[i]);
  }
  return o;
}
/* Promedio en ventana k×k. borde "cero": fuera de la imagen vale 0; "espejo": se refleja (y redondea, como en 8 bits). */
function caja(a, w, h, k, borde) {
  const r = k >> 1, t = new Float64Array(w * h), o = new Float32Array(w * h), esp = (i, n) => i < 0 ? -i : i >= n ? 2 * n - 2 - i : i;
  const pasa = (src, dst, n, m, sn, sm) => {
    for (let j = 0; j < m; j++) {
      let s = 0; const g = i => i >= 0 && i < n ? src[j * sm + i * sn] : borde === "cero" ? 0 : src[j * sm + esp(i, n) * sn];
      for (let i = -r; i <= r; i++) s += g(i);
      for (let i = 0; i < n; i++) { dst[j * sm + i * sn] = s; s += g(i + r + 1) - g(i - r); }
    }
  };
  pasa(a, t, w, h, 1, w); pasa(t, o, h, w, w, 1);
  for (let i = 0; i < o.length; i++) o[i] = borde === "cero" ? o[i] / (k * k) : redondo(o[i] / (k * k));
  return o;
}
/* Zonas conectadas (8 vecinos): etiquetas en orden de aparición, y cuántos píxeles tiene cada una. */
function zonas(b, w, h) {
  const e = new Int32Array(w * h), n = [0], pila = [];
  for (let i = 0; i < b.length; i++) if (b[i] && !e[i]) {
    const id = n.length; n.push(0); e[i] = id; pila.push(i);
    while (pila.length) {
      const p = pila.pop(), y = Math.floor(p / w), x = p - y * w; n[id]++;
      for (const [a, c] of VEC) { const Y = y + a, X = x + c, q = Y * w + X; if (Y >= 0 && X >= 0 && Y < h && X < w && b[q] && !e[q]) { e[q] = id; pila.push(q); } }
    }
  }
  return [e, n];
}

/* ---------- campo visual ---------- */
function resolver3(A, b) {                                   // sistema de 3×3 por eliminación
  const M = A.map((f, i) => [...f, b[i]]);
  for (let i = 0; i < 3; i++) {
    let p = i; for (let j = i + 1; j < 3; j++) if (Math.abs(M[j][i]) > Math.abs(M[p][i])) p = j;
    [M[i], M[p]] = [M[p], M[i]];
    for (let j = 0; j < 3; j++) if (j !== i) { const f = M[j][i] / M[i][i]; for (let k = i; k < 4; k++) M[j][k] -= f * M[i][k]; }
  }
  return M.map((f, i) => f[3] / f[i]);
}
function circulo(b, v, W, H) {
  const P = new Set(), mete = (x, y) => { if (x > 2 && x < W - 3 && y > 2 && y < H - 3) P.add(y * W + x); };
  for (let y = 0; y < H; y++) { let a = -1, z = -1; for (let x = 0; x < W; x++) if (b[y * W + x]) { if (a < 0) a = x; z = x; } if (a >= 0) { mete(a, y); mete(z, y); } }
  for (let x = 0; x < W; x++) { let a = -1, z = -1; for (let y = 0; y < H; y++) if (b[y * W + x]) { if (a < 0) a = y; z = y; } if (a >= 0) { mete(x, a); mete(x, z); } }
  const t = [...P].map(p => [p % W, Math.floor(p / W)]); if (t.length < 30) return [0];
  let q = t, cx, cy, r;
  for (let n = 0; n < 8; n++) {
    const A = [[1e-6, 0, 0], [0, 1e-6, 0], [0, 0, 1e-6]], B = [0, 0, 0];
    for (const [x, y] of q) { const f = [x, y, 1], s = x * x + y * y; for (let i = 0; i < 3; i++) { B[i] += f[i] * s; for (let j = 0; j < 3; j++) A[i][j] += f[i] * f[j]; } }
    const [a, c, d] = resolver3(A, B); cx = a / 2; cy = c / 2; r = Math.sqrt(Math.max(d + cx * cx + cy * cy, 1));
    const dif = t.map(([x, y]) => Math.abs(Math.hypot(x - cx, y - cy) - r)), lim = Math.max(1.5, mediana(dif)), k = t.filter((_, i) => dif[i] <= lim);
    if (k.length < 20) break; q = k;
  }
  const mx = Math.max(H, W); if (!(r > .1 * mx && r < 1.2 * mx)) return [0];
  let nb = 0, nd = 0, bd = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const u = b[y * W + x], g = (x - cx) ** 2 + (y - cy) ** 2 <= r * r; nb += u; nd += g; if (g) bd += u; }
  const calza = t.filter(([x, y]) => Math.abs(Math.hypot(x - cx, y - cy) - r) <= 2).length / t.length, s = [];
  for (let i = 0; i < 72; i++) {
    const c = Math.cos(Math.PI * i / 36), n = Math.sin(Math.PI * i / 36), z = [.94, 1.06].map(k => { const y = cy + k * r * n, x = cx + k * r * c; return y >= 0 && y < H && x >= 0 && x < W ? v[Math.floor(y) * W + Math.floor(x)] : null; });
    if (z[0] !== null && z[1] !== null) s.push((z[0] - z[1]) / (z[0] + z[1] + 10));
  }
  if (s.length < 20) return [0];
  return [Math.sqrt(bd / Math.max(nd, 1) * (1 - (nb - bd) / Math.max(nb, 1)) ** 2 * calza) * Math.max(mediana(s), 0), cx, cy, r];
}
function campo(d, w, h) {
  const e = 400 / Math.max(h, w), W = Math.max(1, redondo(w * e)), H = Math.max(1, redondo(h * e)), p = redimensionar(d, w, 0, 0, w, h, W, H);
  let v = new Float32Array(W * H); for (let i = 0; i < v.length; i++) v[i] = Math.max(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
  v = caja(caja(v, W, H, 5, "espejo"), W, H, 5, "espejo");
  const hi = new Float64Array(256); v.forEach(q => hi[q]++);
  let mu = 0, q1 = 0, m1 = 0, u = 0, mj = 0; for (let i = 0; i < 256; i++) mu += i * hi[i] / v.length;        // umbral de Otsu
  for (let i = 0; i < 256; i++) { const pi = hi[i] / v.length; m1 *= q1; q1 += pi; const q2 = 1 - q1; if (Math.min(q1, q2) < 1e-7 || Math.max(q1, q2) > 1 - 1e-7) continue; m1 = (m1 + i * pi) / q1; const m2 = (mu - q1 * m1) / q2, s = q1 * q2 * (m1 - m2) ** 2; if (s > mj) { mj = s; u = i; } }
  let mejor = [0];
  for (const k of [1, .7, .5, .35, .22, .13]) {
    const [et, n] = zonas(v.map(q => q > k * u ? 1 : 0), W, H); if (n.length < 2) continue;
    let g = 1; for (let i = 2; i < n.length; i++) if (n[i] > n[g]) g = i;
    const c = circulo(Uint8Array.from(et, q => q === g ? 1 : 0), v, W, H); if (c[0] > mejor[0]) mejor = c;
  }
  return mejor[0] > .1 ? mejor.slice(1).map(a => a / e) : null;
}

/* ---------- filtros ---------- */
function preparar(d, w, h, c) {
  const [cx, cy, r] = c || [w / 2, h / 2, Math.hypot(w, h) / 2], x0 = Math.floor(Math.max(cx - r, 0)), y0 = Math.floor(Math.max(cy - r, 0)), x1 = Math.floor(Math.min(cx + r, w)), y1 = Math.floor(Math.min(cy + r, h));
  const e = D / (2 * r), W = Math.floor(Math.floor((x1 - x0) * e) / 2) * 2, H = Math.floor(Math.floor((y1 - y0) * e) / 2) * 2, p = redimensionar(d, w, x0, y0, x1, y1, W, H);
  const m = new Uint8Array(W * H), util = new Uint8Array(W * H), R1 = (.475 * D) ** 2, R2 = (.475 * D - 9) ** 2;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const q = (x - (cx - x0) * e) ** 2 + (y - (cy - y0) * e) ** 2, i = y * W + x; m[i] = q <= R1; util[i] = q <= R2 && x > 8 && y > 8 && x < W - 9 && y < H - 9; }
  return { p, m, util, W, H, x0, y0, e };
}
function brillo(p, m, W, H) {
  const x = new Float32Array(W * H), a = new Float32Array(W * H), LG = Float64Array.from({ length: 256 }, (_, i) => Math.log(i + 4));
  for (let i = 0; i < x.length; i++) { x[i] = (LG[p[3 * i]] + LG[p[3 * i + 1]] + LG[p[3 * i + 2]]) / 3; a[i] = m[i] ? x[i] : 0; }
  const b = q => caja(caja(q, W, H, 43, "cero"), W, H, 43, "cero"), n = b(a), k = b(Float32Array.from(m));
  for (let i = 0; i < x.length; i++) x[i] = m[i] ? x[i] - n[i] / Math.max(k[i], 1e-3) : 0;
  return x;
}
const T = [...Array(11)].map((_, i) => i - 5), G0 = (g => { const s = suma(g); return g.map(v => v / s); })(T.map(t => Math.exp(-t * t / (2 * SIG * SIG))));
const G2 = (g => { const m = media(g); g = g.map(v => v - m); const s = suma(g.map(Math.abs)) / 2; return g.map(v => v / s); })(T.map((t, i) => (t * t / (SIG * SIG) - 1) * G0[i]));
const G1 = (g => { const s = Math.sqrt(1 / suma(g.map((v, i) => v * T[i]))) / SIG; return g.map(v => v * s); })(T.map((t, i) => t * G0[i]));
function separable(a, w, h, kx, ky) {
  const t = new Float32Array(w * h), o = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let s = 0; const f = y * w; for (let k = -5; k <= 5; k++) { const q = x + k; s += kx[k + 5] * a[f + (q < 0 ? 0 : q >= w ? w - 1 : q)]; } t[f + x] = s; }
  for (let y = 0; y < h; y++) for (let k = -5; k <= 5; k++) { const q = y + k, f = (q < 0 ? 0 : q >= h ? h - 1 : q) * w, g = y * w, c = ky[k + 5]; for (let x = 0; x < w; x++) o[g + x] += c * t[f + x]; }
  return o;
}
function banco(a, w, h) {
  const xx = separable(a, w, h, G2, G0), yy = separable(a, w, h, G0, G2), xy = separable(a, w, h, G1, G1), n = w * h;
  const R = new Float32Array(n).fill(-1e9), A = new Uint8Array(n), r = new Float32Array(n), z = new Float32Array(n), tot = suma(PESOS);
  for (let i = 0; i < NA; i++) {
    const c = Math.cos(Math.PI * i / NA), s = Math.sin(Math.PI * i / NA), ss = s * s, sc = 2 * s * c, cc = c * c;
    for (let j = 0; j < n; j++) r[j] = ss * xx[j] - sc * xy[j] + cc * yy[j];
    z.fill(0);
    PASOS.forEach((k, q) => {
      const dy = Math.floor(k * s + .5), dx = Math.floor(k * c + .5), p = PESOS[q] / tot, d = dy * w + dx, xa = Math.max(-dx, 0), xb = w - Math.max(dx, 0);
      for (let y = Math.max(-dy, 0), yb = h - Math.max(dy, 0); y < yb; y++) for (let j = y * w + xa, f = y * w + xb; j < f; j++) z[j] += p * r[j + d];
    });
    for (let j = 0; j < n; j++) if (z[j] > R[j]) { R[j] = z[j]; A[j] = i; }
  }
  return [R, A];
}
function mediana32(v) { v = v.slice().sort(); const n = v.length; return n % 2 ? v[n >> 1] : (v[n / 2 - 1] + v[n / 2]) / 2; }
function respuestas(L, mm, W, H) {
  const Z = new Float32Array(W * H).fill(-1e9), O = new Uint8Array(W * H);
  for (const k of [1, 2]) {
    const w = W / k, h = H / k; let a = L;
    if (k > 1) { a = new Float32Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = 2 * y * W + 2 * x; a[y * w + x] = (L[i] + L[i + 1] + L[i + W] + L[i + W + 1]) / 4; } }
    const [R, A] = banco(a, w, h), v = new Float32Array(w * h); let n = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (mm[k * y * W + k * x]) v[n++] = R[y * w + x];
    const u = v.subarray(0, n), med = mediana32(u), s = Math.max(1.4826 * mediana32(u.map(q => Math.abs(q - med))), .006);
    for (let i = 0; i < R.length; i++) R[i] = (R[i] - med) / s;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = y * W + x; let z, o;
      if (k === 1) { z = R[i]; o = A[i]; }
      else {
        const fy = (y + .5) / 2 - .5, fx = (x + .5) / 2 - .5, ya = Math.floor(fy), xa = Math.floor(fx), p = fy - ya, q = fx - xa, y1 = Math.max(ya, 0) * w, y2 = Math.min(ya + 1, h - 1) * w, x1 = Math.max(xa, 0), x2 = Math.min(xa + 1, w - 1);
        z = (R[y1 + x1] * (1 - q) + R[y1 + x2] * q) * (1 - p) + (R[y2 + x1] * (1 - q) + R[y2 + x2] * q) * p; o = A[(y >> 1) * w + (x >> 1)];
      }
      if (z > Z[i]) { Z[i] = z; O[i] = o; }
    }
  }
  for (let i = 0; i < Z.length; i++) if (!mm[i]) Z[i] = 0;
  return [Z, O];
}

/* ---------- de píxeles a líneas ---------- */
function bil(M, w, h, y, x) {
  y = Math.min(Math.max(y, 0), h - 1.001); x = Math.min(Math.max(x, 0), w - 1.001);
  const i = Math.floor(y), j = Math.floor(x), a = y - i, b = x - j, p = i * w + j;
  return (M[p] * (1 - a) + M[p + w] * a) * (1 - b) + (M[p + 1] * (1 - a) + M[p + w + 1] * a) * b;
}
function vecinos3(b, w, h, todos) {                          // dilata (todos=false) o encoge (todos=true) en 3×3; el borde no cuenta
  const o = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let r = todos;
    for (let i = Math.max(y - 1, 0); i <= Math.min(y + 1, h - 1) && r === todos; i++) for (let j = Math.max(x - 1, 0); j <= Math.min(x + 1, w - 1); j++) if (!!b[i * w + j] !== todos) { r = !todos; break; }
    o[y * w + x] = r;
  }
  return o;
}
function crestas(Z, O, w, h) {
  const b = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x, z = Z[i]; if (!(z > BAJO)) continue;
    const a = O[i] * Math.PI / NA, ny = Math.cos(a), nx = -Math.sin(a);
    if (z >= bil(Z, w, h, y + ny, x + nx) && z >= bil(Z, w, h, y - ny, x - nx)) b[i] = 1;
  }
  return vecinos3(vecinos3(b, w, h, false), w, h, true);
}
function adelgazar(b, w, h) {                                // Guo-Hall
  let pts = []; for (let i = 0; i < b.length; i++) if (b[i]) pts.push(i);
  const g = (y, x) => y >= 0 && x >= 0 && y < h && x < w ? b[y * w + x] : 0;
  for (; ;) {
    let n = 0;
    for (const paso of [0, 1]) {
      const fuera = pts.filter(i => {
        const y = Math.floor(i / w), x = i - y * w, p2 = g(y - 1, x), p3 = g(y - 1, x + 1), p4 = g(y, x + 1), p5 = g(y + 1, x + 1), p6 = g(y + 1, x), p7 = g(y + 1, x - 1), p8 = g(y, x - 1), p9 = g(y - 1, x - 1);
        const c = (!p2 & (p3 | p4)) + (!p4 & (p5 | p6)) + (!p6 & (p7 | p8)) + (!p8 & (p9 | p2)); if (c !== 1) return false;
        const v = Math.min((p9 | p2) + (p3 | p4) + (p5 | p6) + (p7 | p8), (p2 | p3) + (p4 | p5) + (p6 | p7) + (p8 | p9));
        return v >= 2 && v <= 3 && !(paso ? (p2 | p3 | !p5) & p4 : (p6 | p7 | !p9) & p8);
      });
      for (const i of fuera) b[i] = 0;
      n += fuera.length; pts = pts.filter(i => b[i]);
    }
    if (!n) return b;
  }
}
function ordenar(q, w) {
  const P = new Set(q), nb = p => VEC.map(([a, c]) => p + a * w + c);
  const c = [q.find(p => nb(p).filter(v => P.has(v)).length <= 1) ?? q[0]]; P.delete(c[0]);
  for (; ;) { const s = nb(c[c.length - 1]).find(v => P.has(v)); if (s === undefined) return c.map(p => [Math.floor(p / w), p % w]); c.push(s); P.delete(s); }
}
function tramos(s, w, h) {
  const cruce = new Uint8Array(w * h);
  for (let i = 0; i < s.length; i++) if (s[i]) { const y = Math.floor(i / w), x = i - y * w; let n = 1; for (const [a, c] of VEC) { const Y = y + a, X = x + c; if (Y >= 0 && X >= 0 && Y < h && X < w) n += s[Y * w + X]; } cruce[i] = n > 3; }
  const d = vecinos3(cruce, w, h, false); for (let i = 0; i < s.length; i++) if (d[i]) s[i] = 0;
  const [e, n] = zonas(s, w, h), q = n.map(() => []); e.forEach((v, i) => { if (v) q[v].push(i); });
  return q.filter(a => a.length >= 5).map(a => ordenar(a, w));
}
const raizDe = (p, i) => { while (p[i] !== i) i = p[i]; return i; };
function unir(tr, hueco = 12, ang = 45) {
  const E = []; for (const c of tr) for (const q of [c.slice(0, 8).reverse(), c.slice(-8)]) { const a = q[q.length - 1], d = [a[0] - q[0][0], a[1] - q[0][1]], n = Math.hypot(...d) + 1e-6; E.push([a, [d[0] / n, d[1] / n]]); }
  const cs = Math.cos(ang * Math.PI / 180), C = [], dot = (a, b) => a[0] * b[0] + a[1] * b[1];
  for (let a = 0; a < E.length; a++) for (let b = (a | 1) + 1; b < E.length; b++) {
    const v = [E[b][0][0] - E[a][0][0], E[b][0][1] - E[a][0][1]], d = Math.hypot(...v); if (d > hueco) continue;
    const al = -dot(E[a][1], E[b][1]); if (al >= cs && (d <= 2.5 || Math.min(dot(E[a][1], v), -dot(E[b][1], v)) / d >= cs)) C.push([d + 9 * (1 - al), a, b]);
  }
  C.sort((p, q) => p[0] - q[0] || p[1] - q[1] || p[2] - q[2]);
  const usa = {}, padre = tr.map((_, i) => i);
  for (const [, a, b] of C) { const ra = raizDe(padre, a >> 1), rb = raizDe(padre, b >> 1); if (!(a in usa) && !(b in usa) && ra !== rb) { usa[a] = b; usa[b] = a; padre[ra] = rb; } }
  const out = [], visto = new Set();
  for (let p = 0; p < E.length; p++) {
    if (visto.has(p >> 1) || p in usa) continue;
    let q = p, l = [];
    for (; ;) { visto.add(q >> 1); l = l.concat(q % 2 ? tr[q >> 1].slice().reverse() : tr[q >> 1]); if (!((q ^ 1) in usa)) break; q = usa[q ^ 1]; }
    out.push(l);
  }
  return out;
}

/* ---------- medidas y decisión ---------- */
function suave(c, k = 7) {
  if (c.length < k) return c;
  const n = k >> 1, q = [...Array(n).fill(c[0]), ...c, ...Array(n).fill(c[c.length - 1])];
  return c.map((_, i) => [0, 1].map(j => { let s = 0; for (let t = 0; t < k; t++) s += q[i + t][j]; return s / k; }));
}
function rasgos(c, L, Z, w, h) {
  const s = suave(c), n = s.length; let largo = 0; for (let i = 1; i < n; i++) largo += Math.hypot(s[i][0] - s[i - 1][0], s[i][1] - s[i - 1][1]);
  const pl = s.map((p, i) => { const a = s[Math.max(i - 1, 0)], b = s[Math.min(i + 1, n - 1)], m = Math.hypot(b[0] - a[0], b[1] - a[1]) + 1e-6, ty = (b[0] - a[0]) / m, tx = (b[1] - a[1]) / m; return [...Array(21)].map((_, k) => bil(L, w, h, p[0] + (k - 10) * tx, p[1] - (k - 10) * ty)); });
  const izq = pl.map(f => media(f.slice(1, 6))), der = pl.map(f => media(f.slice(15, 20))), cen = pl.map(f => media(f.slice(9, 12))), lados = izq.map((v, i) => (v + der[i]) / 2), menor = izq.map((v, i) => Math.min(v, der[i]) - cen[i]);
  const prof = mediana(lados.map((v, i) => v - cen[i]));
  const an = pl.map((f, i) => { const u = Math.max(lados[i] - cen[i], .02) / 2; let t = 0; for (let k = 10; k < 21 && lados[i] - f[k] > u; k++) t++; for (let k = 9; k >= 0 && lados[i] - f[k] > u; k--) t++; return t; });
  const ancho = mediana(an), v = s.map(p => bil(Z, w, h, p[0], p[1])), lg = q => Math.log(Math.max(q, 1e-3)), z = Math.log1p(Math.max(mediana(v), 0));
  const f = [lg(largo), prof / (desv(pl.flatMap(q => [0, 1, 2, 3, 17, 18, 19, 20].map(k => q[k]))) + .02), Math.log1p(Math.max(percentil(v, 20), 0)), z, lg(largo / (ancho + 2)), prof,
    menor.filter(q => q > Math.max(.03, .25 * prof)).length / n, percentil(menor, 20), desv(an) / (ancho + 1), lg(percentil(an, 90) + 1), mediana(izq.map((q, i) => Math.abs(q - der[i]))), desv(cen), Math.hypot(s[0][0] - s[n - 1][0], s[0][1] - s[n - 1][1]) / Math.max(largo, 1)];
  return { f, s, largo, ancho, z };
}
function probabilidad(f, modelo) { let s = 0; for (const a of modelo.arboles) { let n = a[0]; while (typeof n !== "number") n = a[f[n[0]] <= n[1] ? n[2] : n[3]]; s += n; } return s / modelo.arboles.length; }
function contar(rgba, w, h, modelo, umbral = UMBRAL) {
  const t0 = Date.now(), c = campo(rgba, w, h), { p, m, util, W, H, x0, y0, e } = preparar(rgba, w, h, c), L = brillo(p, m, W, H), [Z, O] = respuestas(L, util, W, H);
  const b = crestas(Z, O, W, H), [et, n] = zonas(b, W, H), mx = new Float32Array(n.length); et.forEach((k, i) => { if (k && Z[i] > mx[k]) mx[k] = Z[i]; });
  const sk = adelgazar(Uint8Array.from(et, k => k && mx[k] > ALTO ? 1 : 0), W, H);
  const todas = unir(tramos(sk, W, H)).filter(q => q.length >= .75 * MINIMO).map(q => rasgos(q, L, Z, W, H)).filter(r => r.largo >= MINIMO && r.z > Math.log(4));
  const cs = todas.map(r => ({ ...r, prob: probabilidad(r.f, modelo), q: r.s.filter((_, i) => i % 2 === 0) })).filter(r => r.prob >= umbral), padre = cs.map((_, i) => i), d2 = (a, q) => (a[0] - q[0]) ** 2 + (a[1] - q[1]) ** 2;
  for (let a = 0; a < cs.length; a++) for (let q = 0; q < a; q++) if (cs[a].q.some(u => cs[q].q.some(v => d2(u, v) <= HUECO ** 2))) padre[raizDe(padre, a)] = raizDe(padre, q);
  const g = {}; cs.forEach((r, i) => (g[raizDe(padre, i)] ??= []).push(r));
  const fibras = Object.values(g).map(t => {
    t.sort((a, q) => q.largo - a.largo); let largo = 0; const ya = [];
    for (const r of t) { largo += r.largo * (ya.length ? r.q.filter(u => !ya.some(v => d2(u, v) <= 144)).length / r.q.length : 1); ya.push(...r.q); }
    return { prob: Math.max(...t.map(r => r.prob)), largo: largo / D, ancho: (t[0].ancho || 1) / D, lineas: t.map(r => r.q.map(([y, x]) => [x / e + x0, y / e + y0])) };
  }).sort((a, q) => q.largo - a.largo);
  return { fibras, campo: c, candidatas: todas.length, ms: Date.now() - t0 };
}
if (typeof module !== "undefined" && module.exports) module.exports = { contar, campo };
else if (typeof document === "undefined") raiz.onmessage = ({ data: q }) => { try { raiz.postMessage(contar(q.rgba, q.w, q.h, q.modelo)); } catch (x) { raiz.postMessage({ error: String(x) }); } };
else raiz.Contador = { contar, campo };
})(typeof self !== "undefined" ? self : this);
