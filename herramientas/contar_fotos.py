"""Cuenta las esferas visibles de la mariposa en una foto, separadas en 6 cm, 2 cm y 1 cm.

1. Máscara de la mariposa: lo blanco/dorado brillante, cerrado y la región conectada más grande.
2. Doradas (1 cm): por color (tono dorado), separadas con transformada de distancia y máximos locales.
3. Blancas grandes (6 cm) y medianas (2 cm): Hough sobre la parte blanca, con radios según la escala.
La escala (px por cm) se pasa por argumento: se mide con las esferas de 6 cm de cada foto.

Uso:
    .venv/bin/python herramientas/contar_fotos.py FOTO SALIDA PX_POR_CM ["x1,y1 x2,y2 ..."]

    FOTO        foto de la mariposa
    SALIDA      imagen con las esferas marcadas (rojo 6 cm, verde 2 cm, morado doradas de 1 cm)
    PX_POR_CM   escala de la foto (p. ej. 11.7 si una esfera de 6 cm mide ~70 px)
    contorno    opcional: polígono de la mariposa en pixeles (ver contorno_frente.txt)

Limitaciones conocidas: las grandes solo se aceptan si su interior es liso (se quedan cortas cuando
están tapadas a medias) y las doradas pálidas se confunden con la sombra de las blancas.
"""
import sys
import cv2
import numpy as np

src, out, px_cm = sys.argv[1], sys.argv[2], float(sys.argv[3])
img = cv2.imread(src)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
H, S, V = cv2.split(hsv)

# 1. Mariposa: pixeles claros (blanco) o dorados; se cierra y se queda la región más grande.
white = ((S < 45) & (V > 150)).astype(np.uint8)
goldm = ((H >= 12) & (H <= 34) & (S >= 45) & (V >= 90)).astype(np.uint8)
body = cv2.morphologyEx(white | goldm, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
n, labels, st, _ = cv2.connectedComponentsWithStats(body)
biggest = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
mask = (labels == biggest).astype(np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
mask = np.zeros_like(mask)
cv2.drawContours(mask, cnts, -1, 1, -1)

if len(sys.argv) > 4:
    # Contorno marcado a mano: "x1,y1 x2,y2 ..." (manda sobre la máscara automática).
    pts = np.array([[int(v) for v in p.split(',')] for p in sys.argv[4].split()], np.int32)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    cnts = [pts.reshape(-1, 1, 2)]

def inside(x, y):
    return 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]

r6, r2, r1 = 3.0 * px_cm, 1.0 * px_cm, 0.5 * px_cm  # radios esperados en px

# 2. Doradas: máscara de color dentro de la mariposa; cada máximo de la transformada de distancia es una.
g = (goldm & mask) * 255
g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
dist = cv2.distanceTransform(g, cv2.DIST_L2, 3)
k = max(3, int(r1 * 1.6) | 1)
peaks = (dist == cv2.dilate(dist, np.ones((k, k), np.uint8))) & (dist >= r1 * 0.45)
ys, xs = np.nonzero(peaks)
golds = []
for x, y in sorted(zip(xs, ys), key=lambda p: -dist[p[1], p[0]]):
    if all((x - a) ** 2 + (y - b) ** 2 > (r1 * 1.3) ** 2 for a, b in golds):
        golds.append((x, y))

# 3. Blancas: Hough en gris, con las doradas tapadas para que no confundan.
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (5, 5), 0)
def hough(rmin, rmax, dist_min, p2):
    c = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=dist_min, param1=80, param2=p2,
                         minRadius=int(rmin), maxRadius=int(rmax))
    return [] if c is None else [tuple(v) for v in np.round(c[0]).astype(int)]

gray_raw = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray_raw, 60, 140)

def smooth_white(x, y, r):
    """Una esfera grande es una superficie lisa y blanca: pocos bordes y casi nada dorado adentro."""
    disk = np.zeros(gray_raw.shape, np.uint8)
    cv2.circle(disk, (int(x), int(y)), int(r * 0.7), 1, -1)
    area = disk.sum()
    if area == 0:
        return False
    white_frac = (white & disk).sum() / area
    gold_frac = (goldm & disk).sum() / area
    edge_frac = ((edges > 0) & (disk > 0)).sum() / area
    return white_frac > 0.8 and gold_frac < 0.03 and edge_frac < 0.035

cand = [c for c in hough(r6 * 0.7, r6 * 1.3, r6 * 1.2, 20) if inside(c[0], c[1])]
bigs = [c for c in cand if smooth_white(*c)]
meds = []
for x, y, r in hough(r2 * 0.65, r2 * 1.45, r2 * 1.5, 17):
    if not inside(x, y) or goldm[y, x]:
        continue
    if any((x - a) ** 2 + (y - b) ** 2 < (R * 0.9) ** 2 for a, b, R in bigs):
        continue  # brillo o textura dentro de una grande
    meds.append((x, y, r))

vis = img.copy()
cv2.drawContours(vis, cnts, -1, (255, 255, 0), 1)
for x, y, r in bigs:
    cv2.circle(vis, (x, y), r, (0, 0, 255), 2)
for x, y, r in meds:
    cv2.circle(vis, (x, y), r, (0, 200, 0), 1)
for x, y in golds:
    cv2.circle(vis, (int(x), int(y)), int(r1), (255, 0, 255), 1)
cv2.imwrite(out, vis)
print(f"{src}: 6cm={len(bigs)} 2cm={len(meds)} 1cm(doradas)={len(golds)} total={len(bigs)+len(meds)+len(golds)}")
