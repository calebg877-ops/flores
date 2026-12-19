"""
Convierte flores.jpg en una nube de puntos 3D (ramo.bin) con volumen.

Idea: la foto es una vista frontal. Estimamos la profundidad de cada pixel así:
  1. Cuerpo del ramo: elipsoide que sigue el ancho del ramo en cada fila.
  2. Cada flor/hoja (agrupadas por color) se infla como un domo propio.
  3. Micro-relieve de pétalos a partir de la luminosidad.
Luego se genera la parte de atrás y capas internas para que el ramo tenga cuerpo.
Cada punto guarda posición, color y normal (para iluminarlo al girar).
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import colorsys, json, sys

rng = np.random.default_rng(7)
img = np.asarray(Image.open("flores.jpg").convert("RGB")).astype(np.float32)
H, W, _ = img.shape
r, g, b = img[..., 0], img[..., 1], img[..., 2]
mx, mn = img.max(2), img.min(2)

# ---------- máscara del ramo ----------
mask = mx > 30
mask = ndi.binary_opening(mask, iterations=1)
mask = ndi.binary_closing(mask, iterations=2)
lab, n = ndi.label(mask)
sizes = ndi.sum(mask, lab, range(1, n + 1))
keep = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s > 60])
mask = keep
ys, xs = np.where(mask)
y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
print("bbox", x0, x1, y0, y1)

# ---------- clasificación por color ----------
v = mx / 255.0
s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
d = np.maximum(mx - mn, 1e-6)
h = np.zeros_like(mx)
h = np.where(mx == r, ((g - b) / d) % 6, h)
h = np.where(mx == g, (b - r) / d + 2, h)
h = np.where(mx == b, (r - g) / d + 4, h)
h = h * 60.0  # 0..360

cls = np.zeros((H, W), np.uint8)
# 1 follaje, 2 rosa, 3 hortensia/violeta, 4 blanco, 5 azul claro
cls[mask & (h > 55) & (h < 175) & (s > 0.2)] = 1
cls[mask & ((h >= 290) | (h < 25)) & (s > 0.12) & (cls == 0)] = 2
cls[mask & (h >= 225) & (h < 290) & (s > 0.18) & (cls == 0)] = 3
cls[mask & (h >= 175) & (h < 225) & (s > 0.25) & (v > 0.55) & (cls == 0)] = 5
cls[mask & (s < 0.2) & (v > 0.62) & (cls == 0)] = 4
cls[mask & (cls == 0)] = 3
# la zona del papel/listón (parte baja) va aparte
PAPER_Y = 685
cls[PAPER_Y:, :] = np.where(cls[PAPER_Y:, :] == 1, 1, 6)  # 6 = papel/listón

# ---------- cuerpo elipsoidal del ramo ----------
center = np.zeros(H); half = np.ones(H) * 4
for y in range(H):
    row = np.where(mask[y])[0]
    if len(row) > 6:
        lo, hi = np.percentile(row, [2, 98])
        center[y], half[y] = (lo + hi) / 2, max((hi - lo) / 2, 6)
    else:
        center[y], half[y] = np.nan, np.nan
idx = np.arange(H)
ok = ~np.isnan(center)
center = np.interp(idx, idx[ok], center[ok]); half = np.interp(idx, idx[ok], half[ok])
center = ndi.gaussian_filter1d(center, 12); half = ndi.gaussian_filter1d(half, 14)
X = np.arange(W)[None, :].astype(np.float32)
u = np.clip((X - center[:, None]) / half[:, None], -1, 1)
body = 0.26 * half[:, None] * (1 - u ** 2) ** 0.55          # cuerpo delgado, sin efecto de huevo
# la parte baja (tallos) más delgada
fade = np.clip((y1 - np.arange(H)) / 220.0, 0.25, 1.0)[:, None]
body = body * np.where(np.arange(H)[:, None] > PAPER_Y, 0.8, 1.0)

# ---------- domos por flor ----------
dome = np.zeros((H, W), np.float32)
cap = {1: 12, 2: 46, 3: 48, 4: 28, 5: 14, 6: 26}
frac = {1: 0.35, 2: 0.80, 3: 0.50, 4: 0.65, 5: 0.6, 6: 0.4}
offset = {1: -14, 2: 14, 3: 6, 4: 6, 5: 4, 6: 0}
for c in range(1, 7):
    m = ndi.binary_opening(cls == c, iterations=1) if c != 1 else (cls == c)
    L, k = ndi.label(m)
    if k == 0:
        continue
    dt = ndi.distance_transform_edt(m)
    mxs = ndi.maximum(dt, L, range(1, k + 1))
    mxmap = np.zeros(k + 1, np.float32); mxmap[1:] = mxs
    mxpix = mxmap[L]
    dn = np.where(mxpix > 0, dt / np.maximum(mxpix, 1e-6), 0)
    shape = np.sqrt(np.clip(1 - (1 - dn) ** 2, 0, 1))
    hgt = np.minimum(mxpix * frac[c], cap[c])
    dome += np.where(m, shape * hgt + offset[c] * (m), 0)

# micro-relieve de pétalos / hojas
lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
detail = lum - ndi.gaussian_filter(lum, 5)
relief = detail * 22

Z = body + dome + relief
Z = ndi.gaussian_filter(Z, 1.1)
Z = np.where(mask, Z, 0)

# ---------- normales (frente) ----------
gy, gx = np.gradient(ndi.gaussian_filter(Z, 1.6))
sx, sy = gx, -gy   # y hacia arriba

# ---------- colores ----------
def lift(rgb):
    """un poquito más de luz y color, sin lavar el pastel"""
    rgb = rgb / 255.0
    lumc = (rgb * [0.299, 0.587, 0.114]).sum(-1, keepdims=True)
    rgb = lumc + (rgb - lumc) * 1.18
    rgb = np.clip(rgb * 1.10 + 0.015, 0, 1)
    return rgb

# ---------- muestreo de puntos ----------
K = 3.0 / (y1 - y0)              # pixel -> unidades de mundo (ramo ≈ 3 de alto)
cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

pts, cols, nors, rnd = [], [], [], []

def add(px, py, z, col, nrm):
    pts.append(np.stack([(px - cx) * K, -(py - cy) * K, z * K], 1))
    cols.append(col); nors.append(nrm)
    rnd.append(rng.random(len(px)))

ys_, xs_ = np.where(mask)
# densidad: más puntos arriba (flores), algo menos en tallos
keep_p = rng.random(len(ys_)) < 0.33
ys_, xs_ = ys_[keep_p], xs_[keep_p]
jx = xs_ + rng.uniform(-0.5, 0.5, len(xs_)); jy = ys_ + rng.uniform(-0.5, 0.5, len(ys_))
zf = Z[ys_, xs_]
colf = lift(img[ys_, xs_])
nf = np.stack([-sx[ys_, xs_], -sy[ys_, xs_], np.ones(len(xs_))], 1)
nf /= np.linalg.norm(nf, axis=1, keepdims=True)
nf_back = np.stack([-sx[ys_, xs_], -sy[ys_, xs_], -np.ones(len(xs_))], 1)
nf_back /= np.linalg.norm(nf_back, axis=1, keepdims=True)

# frente
add(jx, jy, zf, colf, nf)

# atrás: espejo del volumen, más sobrio y verdoso (se ve el reverso del ramo)
sel = rng.random(len(xs_)) < 0.45
bz = -(zf[sel] * 0.55 + 5)
green = np.array([0.40, 0.52, 0.38])
cb = colf[sel] * 0.80 + green * 0.10
paper = ys_[sel] > PAPER_Y
cb[paper] = colf[sel][paper] * 0.85
add(jx[sel], jy[sel], bz, cb * 0.78, nf_back[sel])

# capas interiores para dar cuerpo cuando giras de lado
for t, p in [(0.30, 0.20), (0.50, 0.20), (0.70, 0.18)]:
    sel2 = rng.random(len(xs_)) < p
    zz = zf[sel2] * (1 - t) + (-(zf[sel2] * 0.55 + 5)) * t
    ci = colf[sel2] * (0.80 - 0.15 * abs(t - 0.5)) + green * 0.10
    add(jx[sel2] + rng.normal(0, 0.8, sel2.sum()), jy[sel2] + rng.normal(0, 0.8, sel2.sum()),
        zz, ci, nf[sel2])

P = np.concatenate(pts).astype(np.float32)
C = np.concatenate(cols).astype(np.float32)
N = np.concatenate(nors).astype(np.float32)
R = np.concatenate(rnd).astype(np.float32)
order = rng.permutation(len(P))          # mezclado => se puede recortar para celulares
P, C, N, R = P[order], C[order], N[order], R[order]
print("puntos:", len(P), "rango z:", P[:, 2].min(), P[:, 2].max(),
      "x:", P[:, 0].min(), P[:, 0].max(), "y:", P[:, 1].min(), P[:, 1].max())

# ---------- guardar binario compacto ----------
# pos: float32 x3 (12B) | color: uint8 x3 | rnd: uint8 | normal: int8 x3 | pad int8 = 20 bytes
rec = np.zeros(len(P), dtype=[("p", "<f4", 3), ("c", "u1", 3), ("r", "u1"), ("n", "i1", 3), ("pad", "i1")])
rec["p"] = P
rec["c"] = np.clip(C * 255, 0, 255).astype(np.uint8)
rec["r"] = (R * 255).astype(np.uint8)
rec["n"] = np.clip(N * 127, -127, 127).astype(np.int8)
rec.tofile("ramo.bin")
json.dump({"count": int(len(P)), "bytes": 20,
           "bbox": [float(P[:, 0].min()), float(P[:, 0].max()), float(P[:, 1].min()),
                    float(P[:, 1].max()), float(P[:, 2].min()), float(P[:, 2].max())]},
          open("ramo.json", "w"))
print("listo ramo.bin", rec.nbytes / 1e6, "MB")
