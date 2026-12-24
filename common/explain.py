import numpy as np
from PIL import Image


def occlusion_map(clf, img, target, grid=7):
    """Tutup tiap kotak gambar, ukur penurunan probabilitas kelas target."""
    base = img.convert("RGB").resize((224, 224), Image.BILINEAR)
    arr = np.asarray(base).copy()
    p0 = clf.predict(base)[target]
    step = 224 // grid
    mean = arr.mean(axis=(0, 1)).astype(np.uint8)
    heat = np.zeros((grid, grid), np.float32)
    for i in range(grid):
        for j in range(grid):
            a = arr.copy()
            a[i*step:(i+1)*step, j*step:(j+1)*step] = mean
            heat[i, j] = max(0.0, p0 - clf.predict(Image.fromarray(a))[target])
    if heat.max() > 0:
        heat /= heat.max()
    return base, heat


def overlay(base, heat, alpha=0.6):
    h = Image.fromarray((heat * 255).astype(np.uint8)).resize(base.size, Image.BICUBIC)
    h = np.asarray(h, np.float32) / 255.0
    b = np.asarray(base, np.float32)
    color = np.zeros_like(b)
    color[..., 0] = 255
    color[..., 1] = 255 * (1 - h)          # kuning -> merah
    a = (h * alpha)[..., None]
    return Image.fromarray((b * (1 - a) + color * a).astype(np.uint8))