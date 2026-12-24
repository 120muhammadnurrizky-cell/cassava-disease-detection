"""Cassava Leaf Doctor - versi desktop (customtkinter).

Tampilan dan halamannya dibuat mengikuti versi web (web_app/app.py):
Beranda, Mulai Analisis, Hasil Deteksi, Informasi Daun, Riwayat Analisis,
Evaluasi Model, dan Pengaturan. Riwayat disimpan di folder yang sama dengan web
(riwayat_data/), jadi keduanya berbagi riwayat.

Jalankan dari folder utama project:
    python desktop_app/app.py
"""
import os
import re
import sys
import json
import math
import time
from datetime import datetime
from types import SimpleNamespace

import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox

import numpy as np
import pandas as pd
import customtkinter as ctk
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps, ImageTk

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from common.inference import Classifier, CLASS_NAMES
from common.info import INFO
from common.explain import occlusion_map, overlay
from common.quality import cek_foto


# =========================================================
# KONFIGURASI
# =========================================================
MODELS = {
    "FP32": os.path.join(BASE, "models", "cassava_fp32_single.onnx"),
    "FP16": os.path.join(BASE, "models", "cassava_fp16.onnx"),
    "Int8": os.path.join(BASE, "models", "cassava_int8.onnx"),
}
EVAL = os.path.join(BASE, "evaluation")
HISTORY_DIR = os.path.join(BASE, "riwayat_data")

METRIK = {
    "FP32": (0.8277, 0.7192),
    "FP16": (0.8280, 0.7199),
    "Int8": (0.8252, 0.7155),
}
MODEL_LABEL = {
    "FP32": "FP32: Standar (akurasi penuh)",
    "FP16": "FP16: Seimbang (ukuran lebih kecil)",
    "Int8": "Int8: Paling ringan (ukuran terkecil)",
}
MODEL_DESC = {
    "FP32": "Ketelitian penuh. Pilihan paling aman, cocok kalau Anda tidak yakin harus memilih yang mana.",
    "FP16": "Ketelitian setengahnya sehingga file lebih kecil. Hasilnya hampir sama dengan FP32.",
    "Int8": "Dikompresi paling kecil, cocok untuk perangkat dengan memori atau penyimpanan terbatas. "
            "Selisih akurasinya sangat tipis.",
}
MODEL_FOR = {
    "FP32": "Pemakaian umum (disarankan)",
    "FP16": "Seimbang antara ukuran dan ketelitian",
    "Int8": "Perangkat dengan memori terbatas",
}
LABEL_TO_KEY = {v: k for k, v in MODEL_LABEL.items()}

# warna (sama dengan web)
GREEN_DARK = "#064b1f"
GREEN = "#1c7c25"
LIME = "#5cb51c"
PILL = "#cfe8bf"
SOFT = "#dcefcf"
BG = "#f1f9ec"
BG_RGB = (241, 249, 236)
HEADER = "#e0f1d4"
TEXT = "#17251d"
MUTED = "#3d5244"
CARD_BORDER = "#e1eee1"
LINE = "#e8e7e6"      # garis pemisah tabel (sama dengan tabel web)
HEAD_BG = "#fcfcfb"   # latar baris judul tabel (sama dengan web)
HEAD_TX = "#6c6b69"   # teks judul kolom (abu-abu, tidak bold, seperti web)
CELL_TX = "#2f2d2b"   # teks isi tabel
BTN = "#0b5a22"       # tombol hijau biasa di web
BTN_HOVER = "#0b693a"
SEL_BG = "#dcefcf"    # latar baris yang dipilih (hijau)
SIDEBAR_W = 270
FONT = "Segoe UI"  # diganti otomatis di App.__init__ (Nunito Sans bila terpasang)

LEAD = ("Aplikasi ini membantu Anda mendeteksi penyakit pada daun singkong menggunakan teknologi "
        "kecerdasan buatan (AI), sehingga petani dapat mengambil tindakan lebih cepat dan tepat.")

# ---------- ikon (SVG yang sama dengan versi web) ----------
LEAF = (
    '<path d="M20 3C10 3 4 8 4 15c0 1.6.4 3 1 4C15 21 21 15 20 3z" fill="#2f8f1f" stroke="#2f8f1f"/>'
    '<path d="M3 22C7 15 11 11 16 8" stroke="#2f8f1f"/>'
    '<path d="M7.5 16.5C10 13 12.5 10.5 16 8" stroke="#dff1d8" stroke-width="1.4"/>'
)
I_SEARCH = '<circle cx="11" cy="11" r="7"/><path d="M21 21l-5-5"/><path d="M8.5 11.5l2 2 3.5-4"/>'
I_SHIELD = '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M8.5 12l2.5 2.5L16 9.5"/>'
I_BOLT = '<path d="M13 2L4 14h7l-1 8 9-12h-7z"/>'
I_SPROUT = '<path d="M12 21v-9"/><path d="M12 12C12 8 9 6 5 6c0 4 2 6 7 6z"/><path d="M12 14c0-3 2-5 6-5 0 4-2 5-6 5z"/>'
I_SUN = ('<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4'
         'M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>')
I_BULB = '<path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-4 10.5c.8.8 1 1.5 1 2.5h6c0-1 .2-1.7 1-2.5A6 6 0 0 0 12 3z"/>'
I_WARN = '<path d="M12 3L2 20h20z"/><path d="M12 10v5M12 17.6v.4"/>'
I_USER = '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 4-6 8-6s8 2 8 6"/>'
I_HOME = '<path d="M3 11l9-8 9 8"/><path d="M5 10v10h5v-6h4v6h5V10"/>'
I_HISTORY = '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l3 2"/>'
I_BOOK = '<path d="M4 5c3-1 6-1 8 1v14c-2-2-5-2-8-1z"/><path d="M20 5c-3-1-6-1-8 1v14c2-2 5-2 8-1z"/>'
I_GEAR = (
    '<path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38'
    'a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73'
    'l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25'
    'a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74'
    'l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/>'
    '<circle cx="12" cy="12" r="3"/>'
)
I_CAMERA = '<path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/>'
I_FLASK = '<path d="M9 3h6M10 3v6L5 19a1.5 1.5 0 0 0 1.3 2h11.4A1.5 1.5 0 0 0 19 19l-5-10V3"/><path d="M7.5 15h9"/>'
I_CHART = '<path d="M4 20V4M4 20h16"/><path d="M8 16v-5M12 16V7M16 16v-8"/>'
I_PLAY = '<path d="M7 4l13 8-13 8z"/>'
I_IMAGE = '<path d="M4 5h16v14H4z"/><circle cx="9" cy="10" r="1.6"/><path d="M4 17l5-4 4 3 3-2 4 3"/>'
I_HAMB = '<path d="M4 6h16M4 12h16M4 18h16"/>'

NAV_ITEMS = [
    ("Beranda", I_HOME),
    ("Riwayat Analisis", I_HISTORY),
    ("Informasi Daun", I_BOOK),
    ("Evaluasi Model", I_CHART),
    ("Pengaturan", I_GEAR),
]


# =========================================================
# GAMBAR: parser SVG path sederhana + penggambar ikon
# =========================================================
_NUM = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def _bezier(p0, p1, p2, p3, n=22):
    pts = []
    for i in range(1, n + 1):
        t = i / n
        a, b, c, d = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3
        pts.append((a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
                    a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]))
    return pts


def _arc(x1, y1, rx, ry, phi_deg, fa, fs, x2, y2, n=28):
    if rx == 0 or ry == 0:
        return [(x2, y2)]
    phi = math.radians(phi_deg)
    cp, sp = math.cos(phi), math.sin(phi)
    dx, dy = (x1 - x2) / 2.0, (y1 - y2) / 2.0
    x1p, y1p = cp * dx + sp * dy, -sp * dx + cp * dy
    rx, ry = abs(rx), abs(ry)
    lam = (x1p ** 2) / (rx ** 2) + (y1p ** 2) / (ry ** 2)
    if lam > 1:
        s = math.sqrt(lam)
        rx, ry = rx * s, ry * s
    num = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    co = math.sqrt(max(0.0, num / den)) if den else 0.0
    if fa == fs:
        co = -co
    cxp, cyp = co * rx * y1p / ry, -co * ry * x1p / rx
    cx = cp * cxp - sp * cyp + (x1 + x2) / 2.0
    cy = sp * cxp + cp * cyp + (y1 + y2) / 2.0

    def ang(ux, uy, vx, vy):
        return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)

    th1 = ang(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dth = ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not fs and dth > 0:
        dth -= 2 * math.pi
    elif fs and dth < 0:
        dth += 2 * math.pi
    pts = []
    for i in range(1, n + 1):
        t = th1 + dth * i / n
        pts.append((cp * rx * math.cos(t) - sp * ry * math.sin(t) + cx,
                    sp * rx * math.cos(t) + cp * ry * math.sin(t) + cy))
    return pts


_ARITY = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "A": 7}


def parse_path(d):
    """Ubah atribut d dari <path> menjadi daftar (titik-titik, tertutup?)."""
    subs, cur = [], []
    x = y = sx = sy = 0.0
    last_c = None
    for cmd, args in re.findall(r"([MmLlHhVvCcSsAaZz])([^MmLlHhVvCcSsAaZz]*)", d):
        c, rel = cmd.upper(), cmd.islower()
        if c == "Z":
            if cur:
                subs.append((cur, True))
            cur, x, y, last_c = [], sx, sy, None
            continue
        nums = [float(v) for v in _NUM.findall(args)]
        n = _ARITY[c]
        first = True
        for i in range(0, len(nums) - n + 1, n):
            v = nums[i:i + n]
            ox, oy = (x, y) if rel else (0.0, 0.0)
            if not cur:
                cur = [(x, y)]
            if c == "M":
                nx, ny = v[0] + ox, v[1] + oy
                if first:
                    if cur and len(cur) > 1:
                        subs.append((cur, False))
                    cur = [(nx, ny)]
                    sx, sy = nx, ny
                else:
                    cur.append((nx, ny))
                x, y, last_c = nx, ny, None
            elif c == "L":
                x, y = v[0] + ox, v[1] + oy
                cur.append((x, y)); last_c = None
            elif c == "H":
                x = v[0] + ox
                cur.append((x, y)); last_c = None
            elif c == "V":
                y = v[0] + oy
                cur.append((x, y)); last_c = None
            elif c == "C":
                p1, p2, p3 = (v[0] + ox, v[1] + oy), (v[2] + ox, v[3] + oy), (v[4] + ox, v[5] + oy)
                cur += _bezier((x, y), p1, p2, p3)
                x, y, last_c = p3[0], p3[1], p2
            elif c == "S":
                p1 = (2 * x - last_c[0], 2 * y - last_c[1]) if last_c else (x, y)
                p2, p3 = (v[0] + ox, v[1] + oy), (v[2] + ox, v[3] + oy)
                cur += _bezier((x, y), p1, p2, p3)
                x, y, last_c = p3[0], p3[1], p2
            elif c == "A":
                nx, ny = v[5] + ox, v[6] + oy
                cur += _arc(x, y, v[0], v[1], v[2], int(v[3]), int(v[4]), nx, ny)
                x, y, last_c = nx, ny, None
            first = False
    if len(cur) > 1:
        subs.append((cur, False))
    return subs


def _shapes(inner):
    out = []
    for name, attrs in re.findall(r"<(path|circle)\b([^>]*)>", inner):
        at = dict(re.findall(r'([\w-]+)="([^"]*)"', attrs))
        if name == "path":
            out.append((parse_path(at["d"]), at))
        else:
            cx, cy, r = float(at["cx"]), float(at["cy"]), float(at["r"])
            pts = [(cx + r * math.cos(t * math.pi / 24), cy + r * math.sin(t * math.pi / 24)) for t in range(49)]
            out.append(([(pts, True)], at))
    return out


def render_icon(inner, px, color, sw=1.8, ss=4):
    """Gambar ikon SVG (kotak 24x24) menjadi gambar RGBA berukuran px x px."""
    S = px * ss
    k = S / 24.0
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for subs, at in _shapes(inner):
        fill = at.get("fill")
        fill = None if fill in (None, "none") else (color if fill == "currentColor" else fill)
        stroke = at.get("stroke", None if fill else color)
        stroke = None if stroke == "none" else stroke
        w = max(1, int(round(float(at.get("stroke-width", sw)) * k)))
        for pts, closed in subs:
            P = [(a * k, b * k) for a, b in pts]
            if fill and len(P) > 2:
                d.polygon(P, fill=fill)
            if stroke and len(P) > 1:
                Q = P + [P[0]] if closed else P
                d.line(Q, fill=stroke, width=w, joint="curve")
                r = w / 2.0
                for qx, qy in (Q[0], Q[-1]):
                    d.ellipse((qx - r, qy - r, qx + r, qy + r), fill=stroke)
    return img.resize((px, px), Image.LANCZOS)


def _xf(pts, ang, trans, sc):
    """rotate(ang 50 82) translate(trans) scale(sc) seperti di SVG logo web."""
    a = math.radians(ang)
    out = []
    for x, y in pts:
        x, y = x * sc + trans[0], y * sc + trans[1]
        dx, dy = x - 50, y - 82
        out.append((50 + dx * math.cos(a) - dy * math.sin(a), 82 + dx * math.sin(a) + dy * math.cos(a)))
    return out


def render_logo(px, ss=4):
    S = px * ss
    k = S / 100.0
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    leaf = parse_path("M50 82C24 62 24 30 50 6C76 30 76 62 50 82z")[0][0]

    def poly(pts, fill):
        d.polygon([(x * k, y * k) for x, y in pts], fill=fill)

    poly(_xf(leaf, -58, (9, 15), 0.82), "#6cbf1f")
    poly(_xf(leaf, 58, (9, 15), 0.82), "#3f9b1c")
    poly(leaf, "#13752b")
    d.line([(50 * k, 80 * k), (50 * k, 22 * k)], fill="#8fd05a", width=int(2.5 * k))
    d.ellipse((31 * k, 41 * k, 69 * k, 79 * k), fill="#ffffff")
    w = int(7 * k)
    for a, b in (((50, 49), (50, 71)), ((39, 60), (61, 60))):
        d.line([(a[0] * k, a[1] * k), (b[0] * k, b[1] * k)], fill="#13752b", width=w)
        for p in (a, b):
            d.ellipse((p[0] * k - w / 2, p[1] * k - w / 2, p[0] * k + w / 2, p[1] * k + w / 2), fill="#13752b")
    return img.resize((px, px), Image.LANCZOS)


def render_avatar(px, ss=4):
    S = px * ss
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse((0, 0, S - 1, S - 1), fill=GREEN_DARK)
    ic = render_icon(I_USER, int(px * 0.5), "#ffffff", sw=2.0).resize((int(px * 0.5) * ss, int(px * 0.5) * ss))
    img.alpha_composite(ic, ((S - ic.width) // 2, (S - ic.height) // 2))
    return img.resize((px, px), Image.LANCZOS)


def render_deco(w):
    """Hiasan daun samar di sidebar (sama dengan SVG di web)."""
    h = int(w * 0.75)
    k = w / 200.0
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    spec = [
        ("M105 150C100 100 110 70 150 40", .35, False),
        ("M150 42C140 15 160 2 190 0C192 25 178 42 150 42z", .30, True),
        ("M125 72C95 70 82 50 80 28C110 30 126 46 125 72z", .25, True),
        ("M120 90C135 62 160 58 186 66C170 92 147 100 120 90z", .35, True),
        ("M0 118C60 85 130 130 200 108V150H0z", .22, True),
    ]
    for d_attr, op, filled in spec:
        part = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(part)
        col = (143, 207, 114, int(255 * op))
        for pts, closed in parse_path(d_attr):
            P = [(x * k, y * k) for x, y in pts]
            if filled:
                dr.polygon(P, fill=col)
            else:
                dr.line(P, fill=col, width=max(1, int(2 * k)))
        layer.alpha_composite(part)
    return layer


def aa_round(w, h, r, fill, ss=3):
    """Persegi panjang bersudut bulat dengan tepi halus (RGBA)."""
    w, h = max(2, int(w)), max(2, int(h))
    img = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle((0, 0, w * ss - 1, h * ss - 1), radius=int(r * ss), fill=fill)
    return img.resize((w, h), Image.LANCZOS)


def corner_mask(w, h, tl, tr, br, bl, ss=3):
    """Mask bentuk foto: tiap sudut punya radius elips (rx, ry)."""
    W, H = int(w) * ss, int(h) * ss
    m = Image.new("L", (W, H), 255)
    for (rx, ry), pos in ((tl, "tl"), (tr, "tr"), (br, "br"), (bl, "bl")):
        rx, ry = int(rx * ss), int(ry * ss)
        if rx <= 0 or ry <= 0:
            continue
        el = Image.new("L", (rx * 2, ry * 2), 0)
        ImageDraw.Draw(el).ellipse((0, 0, rx * 2 - 1, ry * 2 - 1), fill=255)
        if pos == "tl":
            m.paste(el.crop((0, 0, rx, ry)), (0, 0))
        elif pos == "tr":
            m.paste(el.crop((rx, 0, rx * 2, ry)), (W - rx, 0))
        elif pos == "br":
            m.paste(el.crop((rx, ry, rx * 2, ry * 2)), (W - rx, H - ry))
        else:
            m.paste(el.crop((0, ry, rx, ry * 2)), (0, H - ry))
    return m.resize((int(w), int(h)), Image.LANCZOS)


def blend(arr, color, alpha):
    arr[..., :3] = arr[..., :3] * (1 - alpha[..., None]) + np.array(color, dtype=np.float32) * alpha[..., None]


def make_wave(W, H):
    """Tiga lapis ombak hijau (path sama dengan web), lebar W tinggi H."""
    ss = 2
    out = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0))
    layers = [
        ("M0 55C190 5 390 -5 650 40S1120 45 1440 0V120H0z", (169, 217, 139, int(255 * .75))),
        ("M0 82C260 30 520 35 800 70S1220 65 1440 30V120H0z", (95, 174, 59, 255)),
        ("M0 105C300 70 560 68 850 95S1260 90 1440 65V120H0z", (47, 139, 54, 255)),
    ]
    for d_attr, col in layers:
        part = Image.new("RGBA", out.size, (0, 0, 0, 0))
        for pts, _ in parse_path(d_attr):
            P = [(x * W * ss / 1440.0, y * H * ss / 120.0) for x, y in pts]
            ImageDraw.Draw(part).polygon(P, fill=col)
        out.alpha_composite(part)
    return out.resize((W, H), Image.LANCZOS)


# =========================================================
# RIWAYAT (format sama dengan web: satu .json + satu .png per analisis)
# =========================================================
def load_history():
    try:
        names = sorted(os.listdir(HISTORY_DIR), reverse=True)
    except OSError:
        return []
    items = []
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(HISTORY_DIR, name), "r", encoding="utf-8") as f:
                row = json.load(f)
            with Image.open(os.path.join(HISTORY_DIR, row["file"])) as im:
                row["image"] = im.convert("RGB")
            items.append(row)
        except (OSError, ValueError, KeyError):
            continue
    return items


def add_history(item):
    os.makedirs(HISTORY_DIR, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    item["file"] = stem + ".png"
    item["image"].save(os.path.join(HISTORY_DIR, item["file"]))
    row = {k: v for k, v in item.items() if k != "image"}
    tmp = os.path.join(HISTORY_DIR, stem + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(row, f, ensure_ascii=False)
    os.replace(tmp, os.path.join(HISTORY_DIR, stem + ".json"))


def clear_history():
    try:
        names = os.listdir(HISTORY_DIR)
    except OSError:
        return
    for name in names:
        if name.endswith((".json", ".png", ".tmp", ".migrated")):
            try:
                os.remove(os.path.join(HISTORY_DIR, name))
            except OSError:
                pass


# =========================================================
# BANTUAN UMUM
# =========================================================
def size_mb(n):
    p = MODELS[n]
    return os.path.getsize(p) / 1_000_000 if os.path.isfile(p) else 0.0


def model_exists(n):
    return os.path.isfile(MODELS[n])


# Confusion matrix model FP32 pada test set (3210 gambar). Baris = kelas sebenarnya, kolom = tebakan.
CM_FP32 = [
    [102, 15, 8, 3, 35],
    [32, 207, 16, 25, 48],
    [7, 7, 286, 27, 31],
    [18, 16, 100, 1773, 67],
    [43, 8, 23, 24, 289],
]


def class_report():
    """Precision, Recall, F1 per kelas dihitung dari confusion matrix."""
    cm = np.array(CM_FP32, dtype=float)
    tp = np.diag(cm)
    prec = tp / cm.sum(axis=0)
    rec = tp / cm.sum(axis=1)
    f1 = 2 * prec * rec / (prec + rec)
    rows = []
    for i, c in enumerate(CLASS_NAMES):
        rows.append({"Kelas": c, "Precision": round(float(prec[i]), 4), "Recall": round(float(rec[i]), 4),
                     "F1-Score": round(float(f1[i]), 4), "Jumlah foto": int(cm.sum(axis=1)[i])})
    rows.append({"Kelas": "Rata-rata (macro)", "Precision": round(float(prec.mean()), 4),
                 "Recall": round(float(rec.mean()), 4), "F1-Score": round(float(f1.mean()), 4),
                 "Jumlah foto": int(cm.sum())})
    return pd.DataFrame(rows)


def disease_name(key):
    return INFO[key].get("nama", key)


def asset_folders():
    here = os.path.dirname(os.path.abspath(__file__))
    out = []
    for f in (here, os.path.join(here, "assets"), os.path.join(BASE, "web_app"),
              os.path.join(BASE, "web_app", "assets"), os.path.join(BASE, "assets"), BASE, os.getcwd()):
        if f not in out and os.path.isdir(f):
            out.append(f)
    return out


def find_asset(*stems):
    exts = (".jpg", ".jpeg", ".png", ".webp")
    for folder in asset_folders():
        try:
            files = sorted(os.listdir(folder))
        except OSError:
            continue
        for stem in stems:
            for name in files:
                low = name.lower()
                if low.startswith(stem.lower()) and any(e in low for e in exts):
                    p = os.path.join(folder, name)
                    if os.path.isfile(p):
                        return p
    return None


def load_asset(*stems):
    p = find_asset(*stems)
    if not p:
        return None
    try:
        return Image.open(p).convert("RGB")
    except OSError:
        return None


def pick_font():
    try:
        fams = set(tkfont.families())
    except Exception:
        fams = set()
    for f in ("Nunito Sans", "Nunito", "Segoe UI", "Helvetica Neue", "Arial"):
        if f in fams:
            return f
    return "Segoe UI"


def F(size, bold=False):
    return ctk.CTkFont(family=FONT, size=size, weight="bold" if bold else "normal")


def wrap_text(text, font, maxw):
    lines = []
    for para in text.split("\n"):
        cur = ""
        for w in para.split(" "):
            t = (cur + " " + w).strip()
            if cur == "" or font.measure(t) <= maxw:
                cur = t
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


# =========================================================
# BERANDA: canvas dengan foto, kartu, wave (digambar ulang saat ukuran berubah)
# =========================================================
LEAF_CONF = [  # kiri(0-1), ukuran, durasi(detik), awal(0-1), geser-x, putar-z, putar-x, putar-y, warna
    (.06, 26, 17, .12, 60, 1, 1, 1, "#5fae3b"), (.15, 20, 21, .42, -50, -1, -1, 1, "#8fd36b"),
    (.27, 30, 19, .30, 70, 1, 1, -1, "#3aa535"), (.38, 22, 23, .64, -60, -1, 1, -1, "#2f8b36"),
    (.49, 28, 18, .39, 55, 1, -1, 1, "#6dbb4a"), (.58, 20, 22, .77, -45, -1, 1, 1, "#5fae3b"),
    (.68, 24, 20, .55, 50, 1, -1, -1, "#8fd36b"), (.80, 22, 24, .17, -55, -1, 1, 1, "#3aa535"),
]
LEAF_FRAMES = 36


def _shade(hexcol, f):
    h = hexcol.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    if f > 1:
        return tuple(min(255, int(c + (255 - c) * (f - 1))) for c in (r, g, b))
    return tuple(int(c * f) for c in (r, g, b))


def render_leaf_base(px, color, ss=4):
    """Daun 3D sederhana: dua sisi terang-gelap + tulang daun (sama seperti di web)."""
    n = px * ss
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    k = n / 24.0
    left = [(12, 1), (8, 3), (5.3, 6.5), (4.2, 10.5), (5.5, 15.5), (8.5, 19.8), (12, 23)]
    right = [(12, 1), (16, 3), (18.7, 6.5), (19.8, 10.5), (18.5, 15.5), (15.5, 19.8), (12, 23)]
    d.polygon([(x * k, y * k) for x, y in left], fill=_shade(color, .72) + (255,))
    d.polygon([(x * k, y * k) for x, y in right], fill=_shade(color, 1.28) + (255,))
    # gradasi halus atas terang -> bawah gelap, hanya di area daun
    g = Image.linear_gradient("L").resize((n, n))
    shade = Image.composite(Image.new("RGBA", (n, n), (0, 0, 0, 45)), Image.new("RGBA", (n, n), (255, 255, 255, 70)), g)
    shade.putalpha(ImageChops.multiply(shade.split()[3], im.split()[3]))
    im = Image.alpha_composite(im, shade)
    d = ImageDraw.Draw(im)
    d.line([(12 * k, 3 * k), (12 * k, 21 * k)], fill=(255, 255, 255, 150), width=max(1, int(.9 * k)))
    for a, b in [((12, 9), (8, 6.5)), ((12, 13), (7.5, 10.5)), ((12, 9), (16, 6.5)), ((12, 13), (16.5, 10.5))]:
        d.line([(a[0] * k, a[1] * k), (b[0] * k, b[1] * k)], fill=(255, 255, 255, 80), width=max(1, int(.6 * k)))
    return im.resize((px, px), Image.LANCZOS)


def make_leaf_frames(px, color, rz, rx, ry):
    """Banyak bingkai satu daun yang berputar 3D (jungkir-balik + berputar)."""
    base = render_leaf_base(px, color)
    frames = []
    pad = int(px * 0.6)
    for i in range(LEAF_FRAMES):
        t = i / LEAF_FRAMES
        sx = max(0.14, abs(math.cos(math.radians(360 * t * ry))))
        sy = max(0.30, abs(math.cos(math.radians(360 * t * rx))))
        w, h = max(2, int(px * sx)), max(2, int(px * sy))
        im = base.resize((w, h), Image.LANCZOS)
        canvas = Image.new("RGBA", (px + 2 * pad, px + 2 * pad), (0, 0, 0, 0))
        canvas.paste(im, ((canvas.width - w) // 2, (canvas.height - h) // 2), im)
        canvas = canvas.rotate(360 * t * rz, resample=Image.BICUBIC)
        # bayangan lembut
        sh = Image.new("RGBA", canvas.size, (10, 60, 20, 0))
        sh.putalpha(canvas.split()[3].point(lambda a: int(a * .28)))
        sh = sh.filter(ImageFilter.GaussianBlur(max(1, px // 12)))
        out = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        out.alpha_composite(sh, (max(1, px // 14), max(2, px // 9)))
        out.alpha_composite(canvas)
        frames.append(out)
    return frames


class Hero:
    def __init__(self, app, parent):
        self.app = app
        self.cv = tk.Canvas(parent, bg=BG, highlightthickness=0, bd=0)
        self.cv.pack(fill="both", expand=True)
        self._job = None
        self._keep = []
        self._fonts = {}
        self.btn = None
        self._lf_cache = {}
        self._leaf_items = []
        self._tick_job = None
        self._prog = [c[3] for c in LEAF_CONF]
        self.photo = load_asset("cassava_leaf", "daun_singkong", "hero", "leaf")
        self.thumbs = [
            ("Bercak Daun", load_asset("bercak_daun", "bercak")),
            ("Karat Daun", load_asset("karat_daun", "karat")),
            ("Mosaik Daun", load_asset("mosaik_daun", "mosaik")),
        ]
        self.cv.bind("<Configure>", self._on_cfg)

    def _on_cfg(self, _e):
        if self._job:
            try:
                self.cv.after_cancel(self._job)
            except Exception:
                pass
        self._job = self.cv.after(40, self.draw)

    def fnt(self, px, bold=False):
        key = (int(px), bold)
        if key not in self._fonts:
            self._fonts[key] = tkfont.Font(family=FONT, size=-max(8, int(px)), weight="bold" if bold else "normal")
        return self._fonts[key]

    # ---- hitung posisi semua elemen ----
    def layout(self, u, W, H):
        sc = self.app.sc
        L = SimpleNamespace(u=u)
        x0 = max(14 * sc, 1.9 * u)
        L.x0 = x0
        f_pill, f_title, f_lead, f_feat = self.fnt(1.4 * u, True), self.fnt(4.9 * u, True), self.fnt(1.38 * u), self.fnt(1.04 * u)
        y = 1.0 * u
        pw_ = 2.9 * u + f_pill.measure("Selamat Datang di") + 1.4 * u
        L.pill = (x0, y, x0 + pw_, y + 2.9 * u)
        y += 2.9 * u + 1.1 * u
        L.title_y = y
        L.title_lh = 4.9 * u * 1.0
        y += 2 * L.title_lh + 1.5 * u
        L.lead = wrap_text(LEAD, f_lead, 31 * u)
        L.lead_lh = 1.38 * u * 1.42
        L.lead_y = y
        y += len(L.lead) * L.lead_lh + 1.8 * u
        L.feat_y = y
        L.feat_w = 33 * u
        L.box_w, L.box_h = 3.7 * u, 3.5 * u
        L.feat_lh = 1.04 * u * 1.25
        y += L.box_h + 0.6 * u + 2 * L.feat_lh + 2.6 * u
        L.cta = (x0 + 0.5 * u, y, 21 * u, 4.6 * u)  # x, y, w, h
        y += 4.6 * u + 0.5 * u
        L.wave_h = 6.9 * u
        L.need = y + L.wave_h
        # sisi kanan
        L.pw = W * 0.44
        L.px = W - L.pw
        L.py = 8 * sc
        L.ph = H - L.py
        L.cw = 0.53 * L.pw
        L.pad = 1.4 * u
        f_cp = self.fnt(1.05 * u)
        L.card_lines = wrap_text("Daun singkong merupakan bagian penting dari tanaman singkong yang berfungsi dalam "
                                 "proses fotosintesis dan pertumbuhan tanaman.", f_cp, L.cw - 2 * L.pad)
        L.card_lh = 1.05 * u * 1.5
        th = 4.1 * u
        L.thumb_h = th
        ch = (L.pad + 1.5 * u * 1.3 + 0.7 * u + len(L.card_lines) * L.card_lh + 0.8 * u + 1.1 * u * 1.4 + 0.6 * u
              + th + 0.5 * u + 0.9 * u * 1.4 + L.pad)
        L.ch = ch
        L.cx = W - 1.9 * u - L.cw
        L.cy = H - 7.4 * u - ch
        return L

    def draw(self):
        try:
            if not self.cv.winfo_exists():
                return
            W, H = int(self.cv.winfo_width()), int(self.cv.winfo_height())
            if W < 300 or H < 250:
                return
            key = (W, H, self.app.sidebar_open)
            if key == getattr(self, "_last", None):
                return
            self._last = key
            self._draw(W, H)
        except tk.TclError:
            return

    def _draw(self, W, H):
        app, sc, cv = self.app, self.app.sc, self.cv
        win_w = W + (SIDEBAR_W * sc if app.sidebar_open else 0)
        win_h = max(int(app.winfo_height()), H)
        u = min(win_w / 100.0, win_h * 0.0172)
        for _ in range(8):
            L = self.layout(u, W, H)
            if L.need <= H:
                break
            u *= 0.93
        # siapkan gambar dulu (lambat), baru tukar isi kanvas sekaligus supaya tidak berkedip/pecah
        comp = self.compose(W, H, L)
        new_img = ImageTk.PhotoImage(comp)
        old_btn = self.btn
        cv.delete("all")
        self._keep = []
        self._img = new_img
        cv.create_image(0, 0, image=self._img, anchor="nw")
        self.items(L, W, H)
        self.start_leaves(W, H)
        if old_btn is not None:
            try:
                old_btn.destroy()
            except Exception:
                pass

    # ---- animasi daun jatuh 3D (seperti di web) ----
    def start_leaves(self, W, H):
        cv, sc = self.cv, self.app.sc
        if self._tick_job:
            try:
                cv.after_cancel(self._tick_job)
            except Exception:
                pass
            self._tick_job = None
        self._leaf_items = []
        self._leaf_dim = (W, H)
        for i, (left, size, dur, _p, dx, rz, rx, ry, col) in enumerate(LEAF_CONF):
            px = max(18, int(size * 1.8 * sc))
            key = (i, px)
            if key not in self._lf_cache:
                fr = make_leaf_frames(px, col, rz, rx, ry)
                self._lf_cache[key] = [ImageTk.PhotoImage(f) for f in fr]
            frames = self._lf_cache[key]
            item = cv.create_image(-200, -200, image=frames[0], anchor="center")
            self._leaf_items.append((item, frames, left, dur, dx * sc, px))
        self._tick()

    def _tick(self):
        cv = self.cv
        try:
            W, H = self._leaf_dim
            for i, (item, frames, left, dur, dx, px) in enumerate(self._leaf_items):
                self._prog[i] = (self._prog[i] + 0.045 / dur) % 1.0
                t = self._prog[i]
                x = left * W + dx * math.sin(t * math.pi * 3)
                y = -px + t * (H + 2 * px)
                cv.coords(item, x, y)
                cv.itemconfigure(item, image=frames[int(t * 3 * LEAF_FRAMES) % LEAF_FRAMES])
            self._tick_job = cv.after(45, self._tick)
        except Exception:
            self._tick_job = None

    # ---- satu gambar latar: foto + cincin + wave + kartu + kotak ikon ----
    def compose(self, W, H, L):
        sc, u = self.app.sc, L.u
        bg = Image.new("RGBA", (W, H), BG_RGB + (255,))
        pw, ph, px, py = int(L.pw), int(L.ph), int(L.px), int(L.py)
        shape = corner_mask(pw, ph, (pw * 0.48, ph * 0.40), (26 * sc, 26 * sc), (0, 0), (pw * 0.46, ph * 0.50))
        ring = Image.new("RGBA", (pw, ph), (185, 222, 158, int(255 * .42)))
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        layer.paste(ring, (px - int(24 * sc), py), shape)
        bg.alpha_composite(layer)
        if self.photo is not None:
            pic = ImageOps.fit(self.photo, (pw, ph), Image.LANCZOS, centering=(0.42, 0.5)).convert("RGBA")
        else:
            pic = Image.new("RGBA", (pw, ph), (63, 154, 74, 255))
        a = np.asarray(pic, dtype=np.float32).copy()
        xs = np.linspace(0, 1, pw, dtype=np.float32)[None, :]
        ys = np.linspace(0, 1, ph, dtype=np.float32)[:, None]
        blend(a, (238, 248, 230), np.broadcast_to(np.clip(1 - xs / 0.30, 0, 1) * 0.62, (ph, pw)))
        blend(a, (190, 226, 166), np.broadcast_to(np.clip((ys - 0.72) / 0.28, 0, 1) * 0.9, (ph, pw)))
        blend(a, (255, 255, 255), np.full((ph, pw), 0.10, dtype=np.float32))
        pic = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        layer.paste(pic, (px, py), shape)
        bg.alpha_composite(layer)
        wh = max(40, int(L.wave_h))
        bg.alpha_composite(make_wave(W, wh), (0, H - wh))
        # kartu "Daun Singkong" + bayangan
        cw, ch, cx, cy = int(L.cw), int(L.ch), int(L.cx), int(L.cy)
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sh.alpha_composite(aa_round(cw, ch, 1.4 * u, (0, 40, 10, 60)), (cx, cy + int(8 * sc)))
        bg.alpha_composite(sh.filter(ImageFilter.GaussianBlur(14 * sc)))
        bg.alpha_composite(aa_round(cw, ch, 1.4 * u, (255, 255, 255, 246)), (cx, cy))
        tw = (cw - 2 * L.pad - 2 * 0.8 * u) / 3.0
        ty = cy + ch - L.pad - 0.5 * u - 0.9 * u * 1.4 - L.thumb_h
        L.thumb_xy = []
        for i, (_lbl, im) in enumerate(self.thumbs):
            tx = cx + L.pad + i * (tw + 0.8 * u)
            if im is not None:
                t = ImageOps.fit(im, (int(tw), int(L.thumb_h)), Image.LANCZOS).convert("RGBA")
            else:
                t = Image.new("RGBA", (int(tw), int(L.thumb_h)), (110, 170, 100, 255))
            t.putalpha(corner_mask(t.width, t.height, (.75 * u, .75 * u), (.75 * u, .75 * u), (.75 * u, .75 * u), (.75 * u, .75 * u)))
            bg.alpha_composite(t, (int(tx), int(ty)))
            L.thumb_xy.append((tx + tw / 2.0, ty + L.thumb_h + 0.5 * u))
        # pill "Selamat Datang di"
        x1, y1, x2, y2 = L.pill
        bg.alpha_composite(aa_round(x2 - x1, y2 - y1, (y2 - y1) / 2, (207, 232, 191, 255)), (int(x1), int(y1)))
        # kotak ikon fitur
        colw = L.feat_w / 4.0
        L.feat_cx = []
        for i in range(4):
            cxm = L.x0 + colw * i + colw / 2.0
            L.feat_cx.append(cxm)
            bg.alpha_composite(aa_round(L.box_w, L.box_h, 0.9 * u, (216, 236, 202, 255)),
                               (int(cxm - L.box_w / 2), int(L.feat_y)))
        # halo putih tombol utama
        cx0, cy0, cw0, ch0 = L.cta
        halo = int(0.5 * u)
        bg.alpha_composite(aa_round(cw0 + 2 * halo, ch0 + 2 * halo, (ch0 + 2 * halo) / 2, (255, 255, 255, 235)),
                           (int(cx0 - halo), int(cy0 - halo)))
        return bg

    def icon_photo(self, inner, px, color, sw=1.8):
        im = render_icon(inner, max(8, int(px)), color, sw)
        ph = ImageTk.PhotoImage(im)
        self._keep.append(ph)
        return ph

    def items(self, L, W, H):
        cv, u, app = self.cv, L.u, self.app
        f_pill, f_title, f_lead, f_feat = self.fnt(1.4 * u, True), self.fnt(4.9 * u, True), self.fnt(1.38 * u), self.fnt(1.04 * u)
        # pill
        x1, y1, x2, y2 = L.pill
        cv.create_image(x1 + 0.4 * u, (y1 + y2) / 2, image=self.icon_photo(LEAF, 1.9 * u, GREEN), anchor="w")
        cv.create_text(x1 + 2.9 * u, (y1 + y2) / 2, text="Selamat Datang di", font=f_pill, fill="#0b3d18", anchor="w")
        # judul
        cv.create_text(L.x0, L.title_y, text="Cassava Leaf", font=f_title, fill=GREEN_DARK, anchor="nw")
        y2t = L.title_y + L.title_lh * 0.98
        cv.create_text(L.x0, y2t, text="Doctor", font=f_title, fill=LIME, anchor="nw")
        sx = L.x0 + f_title.measure("Doctor") + 1.2 * u
        sy = y2t + L.title_lh * 0.55
        for (a, b, c, d) in ((0, -1.2, 3.4, -2.0), (0.4, 0.4, 4.0, 0.0), (0.2, 1.7, 2.8, 2.0)):
            cv.create_line(sx + a * u, sy + b * u, sx + c * u, sy + d * u, fill="#3aa535",
                           width=max(3, int(0.3 * u)), capstyle="round")
        # paragraf
        for i, line in enumerate(L.lead):
            cv.create_text(L.x0, L.lead_y + i * L.lead_lh, text=line, font=f_lead, fill="#0f1f14", anchor="nw")
        # fitur
        feats = [(I_SEARCH, "Deteksi\nPenyakit"), (I_SHIELD, "Akurasi\nTinggi"),
                 (I_BOLT, "Cepat &\nMudah"), (I_SPROUT, "Mendukung\nPertanian Sehat")]
        colw = L.feat_w / 4.0
        for i, (ic, label) in enumerate(feats):
            cxm = L.feat_cx[i]
            cv.create_image(cxm, L.feat_y + L.box_h / 2, image=self.icon_photo(ic, L.box_h * 0.55, "#1c6b1d"))
            cv.create_text(cxm, L.feat_y + L.box_h + 0.6 * u, text=label, font=f_feat, fill=TEXT,
                           anchor="n", justify="center")
            if i < 3:
                xx = L.x0 + colw * (i + 1)
                cv.create_line(xx, L.feat_y, xx, L.feat_y + L.box_h + 0.6 * u + 2 * L.feat_lh, fill="#c5dfb7")
        # tombol utama (tombol asli) + coretan kuning
        cx0, cy0, cw0, ch0 = L.cta
        sc = app.sc
        self.btn_img = ctk.CTkImage(light_image=render_icon(I_PLAY, 48, "#ffffff", sw=2.0), size=(int(1.9 * u / sc), int(1.9 * u / sc)))
        self.btn = ctk.CTkButton(
            cv, text="Mulai Analisis  \u2192", image=self.btn_img, compound="left",
            width=int(cw0 / sc), height=int(ch0 / sc), corner_radius=int(ch0 / sc / 2),
            fg_color=GREEN_DARK, hover_color="#0b5a22", text_color="#ffffff", bg_color=BG,
            font=F(max(12, int(1.65 * u / sc)), True), command=lambda: app.show("Mulai Analisis"),
        )
        cv.create_window(cx0, cy0, window=self.btn, anchor="nw")
        yx, yy = cx0 + cw0 + 0.9 * u, cy0 - 0.9 * u
        for (a, b, c, d) in ((0, 0.9, 1.0, 0.0), (0.2, 1.8, 1.8, 1.3), (0.4, 2.6, 2.0, 2.7)):
            cv.create_line(yx + a * u, yy + b * u, yx + c * u, yy + d * u, fill="#f2b51d",
                           width=max(3, int(0.3 * u)), capstyle="round")
        # kartu
        f_h4, f_cp = self.fnt(1.25 * u * 1.15, True), self.fnt(1.05 * u)
        f_cm, f_tl = self.fnt(1.1 * u, True), self.fnt(0.9 * u, True)
        y = L.cy + L.pad
        cv.create_image(L.cx + L.pad, y + 0.75 * u, image=self.icon_photo(LEAF, 1.8 * u, GREEN), anchor="w")
        cv.create_text(L.cx + L.pad + 2.3 * u, y + 0.75 * u, text="Daun Singkong", font=f_h4, fill=GREEN_DARK, anchor="w")
        y += 1.5 * u * 1.3 + 0.7 * u
        for i, line in enumerate(L.card_lines):
            cv.create_text(L.cx + L.pad, y + i * L.card_lh, text=line, font=f_cp, fill="#263a2d", anchor="nw")
        y += len(L.card_lines) * L.card_lh + 0.8 * u
        cv.create_image(L.cx + L.pad, y + 0.7 * u, image=self.icon_photo(I_WARN, 1.5 * u, "#e9a600"), anchor="w")
        cv.create_text(L.cx + L.pad + 2.0 * u, y + 0.7 * u, text="Penyakit Umum:", font=f_cm, fill=TEXT, anchor="w")
        for (lbl, _im), (tx, ty) in zip(self.thumbs, L.thumb_xy):
            cv.create_text(tx, ty, text=lbl, font=f_tl, fill=TEXT, anchor="n")


# =========================================================
# APLIKASI
# =========================================================
UI_K = 0.78  # perkecil seluruh tampilan (1.0 = ukuran asli)


class CameraDialog(ctk.CTkToplevel):
    """Jendela kamera: pratinjau langsung, lalu tombol Ambil Foto. Memakai OpenCV (pip install opencv-python)."""

    def __init__(self, app, cv2):
        super().__init__(app)
        self.app, self.cv2, self.frame, self.job = app, cv2, None, None
        self.title("Ambil Foto Daun")
        self.configure(fg_color=BG)
        self.resizable(False, False)
        self.cap = self._open()
        if self.cap is None:
            self.withdraw()
            messagebox.showerror("Kamera tidak ditemukan",
                                 "Kamera tidak bisa dibuka. Pastikan kamera terpasang, izin kamera aktif, "
                                 "dan tidak sedang dipakai aplikasi lain.")
            self.after(10, self.destroy)
            return
        self.transient(app)
        ctk.CTkLabel(self, text="Arahkan kamera ke daun singkong, lalu tekan Ambil Foto.", font=F(14),
                     text_color=TEXT).pack(padx=20, pady=(16, 8))
        self.view = ctk.CTkLabel(self, text="Membuka kamera...", width=640, height=480, fg_color="#1c241f",
                                 text_color="#ffffff", corner_radius=14, font=F(14))
        self.view.pack(padx=20)
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(pady=16)
        ctk.CTkButton(row, text="  Ambil Foto", image=app.ico(I_CAMERA, 22, "#ffffff", 2.0), compound="left", height=42,
                      width=170, corner_radius=12, fg_color=GREEN_DARK, hover_color="#0b5a22", font=F(15, True),
                      command=self.snap).pack(side="left", padx=6)
        ctk.CTkButton(row, text="Batal", height=42, width=110, corner_radius=12, fg_color=PILL, hover_color="#c2e0ae",
                      text_color=GREEN_DARK, font=F(14, True), command=self.close).pack(side="left", padx=6)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.update_idletasks()
        x = app.winfo_rootx() + (app.winfo_width() - self.winfo_reqwidth()) // 2
        y = app.winfo_rooty() + max(10, (app.winfo_height() - self.winfo_reqheight()) // 2)
        self.geometry("+%d+%d" % (max(0, x), max(0, y)))
        self.after(150, self._modal)
        self.tick()

    def _modal(self):
        try:
            self.grab_set()
            self.focus_force()
        except Exception:
            pass

    def _open(self):
        for idx in (0, 1):
            try:
                if sys.platform.startswith("win"):
                    cap = self.cv2.VideoCapture(idx, self.cv2.CAP_DSHOW)
                else:
                    cap = self.cv2.VideoCapture(idx)
            except Exception:
                continue
            if cap is not None and cap.isOpened():
                ok, _fr = cap.read()
                if ok:
                    return cap
                cap.release()
        return None

    def tick(self):
        if self.cap is None:
            return
        try:
            ok, fr = self.cap.read()
            if ok and fr is not None:
                self.frame = fr
                show = Image.fromarray(np.ascontiguousarray(fr[:, :, ::-1]))  # BGR -> RGB
                show.thumbnail((640, 480))
                self._ph = ctk.CTkImage(light_image=show, size=(show.width, show.height))
                self.view.configure(image=self._ph, text="")
            self.job = self.after(33, self.tick)
        except Exception:
            self.job = None

    def snap(self):
        if self.frame is None:
            return
        im = Image.fromarray(np.ascontiguousarray(self.frame[:, :, ::-1])).convert("RGB")
        self.close()
        self.app.img = im
        self.app.show_preview(im)
        self.app.refresh_info()

    def close(self):
        if self.job:
            try:
                self.after_cancel(self.job)
            except Exception:
                pass
            self.job = None
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        try:
            self.grab_release()
        except Exception:
            pass
        self.destroy()


class App(ctk.CTk):
    def __init__(self):
        ctk.set_widget_scaling(UI_K)
        ctk.set_window_scaling(UI_K)
        super().__init__()
        global FONT
        FONT = pick_font()
        try:
            self.sc = min(max(float(self.winfo_fpixels("1i")) / 96.0, 1.0), 3.0)
        except Exception:
            self.sc = 1.0
        self.sc = self.sc * UI_K
        # pakai skala yang benar-benar dipakai customtkinter (lebih akurat dari rumus di atas)
        try:
            real = float(self._get_widget_scaling())
            if 0.3 < real < 5:
                self.sc = real
        except Exception:
            pass
        ctk.set_appearance_mode("light")
        self.title("Cassava Leaf Doctor")
        try:
            gw = min(1280, int(self.winfo_screenwidth() * 0.94 / self.sc))
            gh = min(780, int((self.winfo_screenheight() - 110) / self.sc))
        except Exception:
            gw, gh = 1280, 760
        self.geometry(f"{gw}x{gh}+10+10")
        self.minsize(900, 560)
        self.configure(fg_color=BG)
        self.cache, self.img, self.last_result = {}, None, None
        self.model_choice = "FP32"
        self.icon_cache = {}
        self.sidebar_open = True
        self.page = None
        self.hero = None
        self._imgs = []
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.build_sidebar()
        self.build_main()
        self.show("Beranda")

    # ---------- ikon ----------
    def ico(self, inner, size, color=GREEN_DARK, sw=1.8):
        key = (inner, size, color, sw)
        if key not in self.icon_cache:
            self.icon_cache[key] = ctk.CTkImage(light_image=render_icon(inner, size * 3, color, sw), size=(size, size))
        return self.icon_cache[key]

    def pic(self, pil, w, h=None):
        """CTkImage dari gambar PIL dengan lebar w (tinggi mengikuti rasio)."""
        h = h or max(1, int(pil.height * w / pil.width))
        im = ctk.CTkImage(light_image=pil, size=(int(w), int(h)))
        self._imgs.append(im)
        return im

    # ---------- sidebar ----------
    def build_sidebar(self):
        sb = ctk.CTkFrame(self, width=SIDEBAR_W, fg_color="#f7fcf4", corner_radius=0)
        sb.grid(row=0, column=0, sticky="ns")
        sb.grid_propagate(False)
        sb.pack_propagate(False)
        self.sidebar = sb
        ctk.CTkButton(sb, text="\u2039", width=34, height=34, corner_radius=17, fg_color="transparent",
                      hover_color="#e3f2da", text_color="#35443a", font=F(24, True),
                      command=self.toggle_sidebar).place(relx=1.0, x=-10, y=10, anchor="ne")
        self.logo96 = ctk.CTkImage(light_image=render_logo(288), size=(96, 96))
        ctk.CTkLabel(sb, text="", image=self.logo96).pack(pady=(34, 0))
        ctk.CTkLabel(sb, text="Cassava Leaf\nDoctor", font=F(22, True), text_color=GREEN_DARK, justify="center").pack(pady=(6, 10))
        ctk.CTkFrame(sb, height=1, fg_color="#e6efe4").pack(fill="x", padx=18, pady=(0, 14))
        self.nav = {}
        for name, inner in NAV_ITEMS:
            b = ctk.CTkButton(
                sb, text="  " + name, image=self.ico(inner, 26, "#243529", 1.9), compound="left", anchor="w",
                height=50, corner_radius=16, fg_color="transparent", hover_color="#eef8ea",
                text_color="#243529", font=F(15), command=lambda n=name: self.show(n),
            )
            b.pack(fill="x", padx=16, pady=3)
            self.nav[name] = b
        # bagian bawah (menempel ke bawah)
        ctk.CTkLabel(sb, text="\u00a9 2025 Cassava Leaf Doctor", font=F(11), text_color="#35443a").pack(side="bottom", pady=(8, 14))
        box = ctk.CTkFrame(sb, fg_color="#dff1d4", corner_radius=18)
        box.pack(side="bottom", fill="x", padx=16)
        ctk.CTkLabel(box, text="", image=self.ico(I_SPROUT, 34, "#2e8b3e", 1.8)).pack(side="left", padx=(14, 8), pady=14)
        ctk.CTkLabel(box, text="Teknologi AI\nuntuk Pertanian\nLebih Sehat", font=F(13, True), text_color="#1c6b1d",
                     justify="left").pack(side="left", pady=14)
        self.deco = ctk.CTkImage(light_image=render_deco(540), size=(SIDEBAR_W - 32, int((SIDEBAR_W - 32) * 0.75)))
        ctk.CTkLabel(sb, text="", image=self.deco, fg_color="transparent").pack(side="bottom", pady=(0, 4))

    def update_nav(self):
        for name, b in self.nav.items():
            on = name == self.page
            b.configure(fg_color=SOFT if on else "transparent", hover_color=SOFT if on else "#eef8ea",
                        text_color=GREEN_DARK if on else "#243529", font=F(15, on))

    # ---------- header + area konten ----------
    def build_main(self):
        main = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        main.grid(row=0, column=1, sticky="nsew", padx=(0, 20), pady=(14, 0))
        self.main = main
        top = ctk.CTkFrame(main, fg_color=HEADER, corner_radius=24, height=80)
        top.pack(fill="x")
        top.pack_propagate(False)
        self.hamb = ctk.CTkButton(top, text="", image=self.ico(I_HAMB, 26, GREEN_DARK, 2.4), width=46, height=46,
                                  corner_radius=14, fg_color=PILL, hover_color="#c2e0ae", border_width=1,
                                  border_color="#bcd6ab", command=self.toggle_sidebar)
        self.hamb.pack(side="left", padx=(18, 10))
        self.logo48 = ctk.CTkImage(light_image=render_logo(144), size=(48, 48))
        ctk.CTkLabel(top, text="", image=self.logo48).pack(side="left", padx=(0, 10))
        tf = ctk.CTkFrame(top, fg_color="transparent")
        tf.pack(side="left")
        ctk.CTkLabel(tf, text="Cassava Leaf Doctor", font=F(22, True), text_color=GREEN_DARK, anchor="w").pack(anchor="w")
        ctk.CTkLabel(tf, text="Deteksi penyakit daun singkong berbasis AI", font=F(13), text_color="#263a2d",
                     anchor="w").pack(anchor="w")
        self.content = ctk.CTkFrame(main, fg_color=BG, corner_radius=0)
        self.content.pack(fill="both", expand=True, pady=(0, 0))
        self.content.bind("<Configure>", self._wrap_later)

    def toggle_sidebar(self):
        self.sidebar_open = not self.sidebar_open
        if self.sidebar_open:
            self.sidebar.grid()
        else:
            self.sidebar.grid_remove()

    # ---------- pindah halaman ----------
    def show(self, name):
        self.page = name
        self.hero = None
        if name == "Mulai Analisis":
            self.img = None  # mulai dari kosong, foto sebelumnya tetap ada di Riwayat
        for w in self.content.winfo_children():
            w.destroy()
        self._imgs = []
        self.update_nav()
        if name == "Beranda":
            self.hero = Hero(self, self.content)
            return
        sc = ctk.CTkScrollableFrame(self.content, fg_color=BG, corner_radius=0)
        sc.pack(fill="both", expand=True)
        body = ctk.CTkFrame(sc, fg_color="transparent", corner_radius=0)
        body.pack(fill="both", expand=True, padx=(34, 40), pady=(14, 20))
        builders = {
            "Mulai Analisis": self.page_analisis, "Hasil Deteksi": self.page_hasil,
            "Informasi Daun": self.page_info, "Riwayat Analisis": self.page_riwayat,
            "Evaluasi Model": self.page_evaluasi, "Pengaturan": self.page_pengaturan,
        }
        builders[name](body)
        for ms in (60, 250, 700, 1500):
            self.after(ms, self.fix_wraps)

    # ---------- teks panjang otomatis ikut lebar jendela ----------
    def _rewrap(self, lb):
        """Atur lebar bungkus teks LANGSUNG dalam piksel layar (tanpa hitungan skala) sesuai lebar wadahnya."""
        try:
            if not lb.winfo_exists():
                return
            cur = int(lb.cget("wraplength") or 0)
            pw = lb.master.winfo_width()
            if cur > 150 and pw > 100:
                px = max(160, pw - 70)
                inner = getattr(lb, "_label", None)
                if inner is not None:
                    if int(float(inner.cget("wraplength") or 0)) != px:
                        inner.configure(wraplength=px)
                else:
                    lb.configure(wraplength=max(200, int(px / self.sc)))
        except Exception:
            pass

    def fix_wraps(self, w=None):
        """Sesuaikan lebar bungkus semua teks panjang dengan lebar wadahnya supaya tidak kepotong."""
        try:
            if w is None:
                w = self.content
            for c in w.winfo_children():
                if isinstance(c, ctk.CTkLabel):
                    try:
                        cur = int(c.cget("wraplength") or 0)
                    except Exception:
                        cur = 0
                    if cur > 150:
                        self._rewrap(c)
                        if not getattr(c, "_wb", False):
                            c._wb = True
                            try:
                                c.master.bind("<Configure>", lambda e, lb=c: self._rewrap(lb), add="+")
                            except Exception:
                                pass
                self.fix_wraps(c)
        except Exception:
            pass

    def _wrap_later(self, _e=None):
        job = getattr(self, "_wrap_job", None)
        if job:
            try:
                self.after_cancel(job)
            except Exception:
                pass
        self._wrap_job = self.after(200, self.fix_wraps)

    def wrap_px(self):
        return max(360, int(self.winfo_width() / self.sc - (SIDEBAR_W if self.sidebar_open else 0) - 200))

    def card(self, parent, color="#ffffff", border=CARD_BORDER):
        return ctk.CTkFrame(parent, fg_color=color, corner_radius=18, border_width=1, border_color=border)

    def soft(self, parent):
        return self.card(parent, "#f1faef", "#deefdc")

    def back_btn(self, p, target="Beranda", label="Kembali ke Beranda"):
        return  # tidak dipakai (web tidak punya tombol ini)
        ctk.CTkButton(p, text="\u2190  " + label, width=10, height=34, corner_radius=100, fg_color=PILL,
                      hover_color="#c2e0ae", text_color=GREEN_DARK, font=F(13, True),
                      command=lambda: self.show(target)).pack(anchor="w", pady=(2, 6))

    def page_title(self, p, text, inner):
        row = ctk.CTkFrame(p, fg_color="transparent")
        row.pack(fill="x", pady=(2, 4))
        ctk.CTkLabel(row, text="", image=self.ico(inner, 36, GREEN_DARK, 1.9)).pack(side="left", padx=(0, 12))
        ctk.CTkLabel(row, text=text, font=F(30, True), text_color=GREEN_DARK).pack(side="left")

    def caption(self, p, text, pady=(0, 8)):
        ctk.CTkLabel(p, text=text, font=F(14), text_color=MUTED, justify="left", anchor="w",
                     wraplength=self.wrap_px()).pack(fill="x", pady=pady)

    def heading(self, p, text, size=20):
        ctk.CTkLabel(p, text=text, font=F(size, True), text_color=TEXT, anchor="w").pack(fill="x", pady=(14, 4))

    def explain(self, p, title, body):
        box = self.soft(p)
        box.pack(fill="x", pady=(2, 10))
        ctk.CTkLabel(box, text=title, font=F(14, True), text_color=TEXT, anchor="w").pack(fill="x", padx=16, pady=(12, 0))
        ctk.CTkLabel(box, text=body, font=F(14), text_color=TEXT, justify="left", anchor="w",
                     wraplength=self.wrap_px() - 40).pack(fill="x", padx=16, pady=(2, 12))

    def model_info(self, p, name):
        sz = size_mb(name)
        size_txt = f"{sz:.2f} MB" if sz else "file tidak ditemukan"
        box = self.soft(p)
        box.pack(fill="x", pady=(4, 8))
        ctk.CTkLabel(box, text=MODEL_LABEL[name], font=F(14, True), text_color=TEXT, anchor="w").pack(fill="x", padx=14, pady=(10, 0))
        ctk.CTkLabel(box, text=MODEL_DESC[name], font=F(13), text_color=TEXT, justify="left", anchor="w",
                     wraplength=self.wrap_px() // 2 - 30).pack(fill="x", padx=14)
        ctk.CTkLabel(box, text=f"Ukuran file: {size_txt}   \u00b7   Akurasi pada data uji: {METRIK[name][0] * 100:.1f}%",
                     font=F(13), text_color="#35513f", anchor="w").pack(fill="x", padx=14, pady=(2, 10))
        return box

    def model_compare(self, p):
        wrap = ctk.CTkFrame(p, fg_color="transparent")
        wrap.pack(fill="x", pady=(2, 6))
        body = self.card(wrap, "#edf7e7", "#e4eddb")
        state = {"open": False}

        def toggle():
            state["open"] = not state["open"]
            if state["open"]:
                body.pack(fill="x", pady=(0, 0))
                btn.configure(text="\u2304   Apa bedanya FP32, FP16, dan Int8?", fg_color="#e2ecd7", hover_color="#dbe7cf")
            else:
                body.pack_forget()
                btn.configure(text="\u203a   Apa bedanya FP32, FP16, dan Int8?", fg_color=BG, hover_color="#e8f1e1")

        btn = ctk.CTkButton(wrap, text="\u203a   Apa bedanya FP32, FP16, dan Int8?", anchor="w", height=36, corner_radius=8,
                            fg_color=BG, hover_color="#e8f1e1", text_color=TEXT, font=F(13),
                            border_width=1, border_color="#d3dfcb", command=toggle)
        btn.pack(fill="x")
        ctk.CTkLabel(body, text="Ketiganya adalah versi dari model AI yang sama. Akurasinya hampir sama (selisih kurang dari "
                                "0,3 poin persen pada data uji), yang paling berbeda adalah ukuran file. Kalau bingung, pilih FP32.",
                     font=F(13), text_color=TEXT, justify="left", anchor="w",
                     wraplength=self.wrap_px() // 2 - 30).pack(fill="x", padx=14, pady=(10, 6))
        rows = []
        for n in MODELS:
            sz = size_mb(n)
            rows.append([n, MODEL_FOR[n], f"{sz:.2f} MB" if sz else "-", f"{METRIK[n][0] * 100:.1f}%"])
        self.grid_table(body, ["Varian", "Cocok untuk", "Ukuran file", "Akurasi uji"], rows,
                        weights=[1, 4, 2, 2], size=12, framed=False)
        ctk.CTkLabel(body, text="Akurasi uji = persentase tebakan yang benar pada data pengujian.", font=F(12),
                     text_color=MUTED, anchor="w").pack(fill="x", padx=14, pady=(0, 10))

    # ---------- tabel berkotak dengan garis (seperti tabel di web) ----------
    def grid_table(self, parent, headers, rows, selectable=False, on_pick=None, weights=None,
                   size=13, head_wrap=0, framed=True):
        """Tabel dengan garis pemisah antar kolom dan antar baris.
        selectable=True menambah kolom kotak centang di kiri: klik baris / centang -> baris terpilih
        (hijau) lalu on_pick(index) dipanggil. Mengembalikan fungsi select(index)."""
        if framed:
            holder = self.card(parent)
            holder.pack(fill="x", pady=(2, 10))
            pad = 12
        else:
            holder = ctk.CTkFrame(parent, fg_color="transparent")
            holder.pack(fill="x", pady=(2, 8))
            pad = 14
        outer = tk.Frame(holder, bg=LINE, bd=0, highlightthickness=0)      # garis tepi luar (1 px)
        outer.pack(fill="x", padx=pad, pady=pad)
        t = tk.Frame(outer, bg="#ffffff", bd=0, highlightthickness=0)
        t.pack(fill="x", padx=1, pady=1)

        off = 1 if selectable else 0
        ncols = len(headers) + off
        n = len(rows)
        total_rows = 2 * (n + 1) - 1
        weights = list(weights) if weights else [1] * len(headers)
        if selectable:
            t.grid_columnconfigure(0, weight=0, minsize=int(54 * self.sc))
        for c, w in enumerate(weights):
            t.grid_columnconfigure(2 * (c + off), weight=w)

        # garis tegak antar kolom + garis datar antar baris (tk.Frame 1 piksel asli)
        for c in range(ncols - 1):
            tk.Frame(t, bg=LINE, width=1, bd=0, highlightthickness=0).grid(
                row=0, column=2 * c + 1, rowspan=total_rows, sticky="ns")
        for i in range(n):
            tk.Frame(t, bg=LINE, height=1, bd=0, highlightthickness=0).grid(
                row=2 * i + 1, column=0, columnspan=2 * ncols - 1, sticky="ew")

        def cell(r, c, bg):
            fr = ctk.CTkFrame(t, fg_color=bg, corner_radius=0, width=1, height=1)
            fr.grid(row=2 * r, column=2 * c, sticky="nsew")
            return fr

        # baris judul
        if selectable:
            cell(0, 0, HEAD_BG)
        for c, h in enumerate(headers):
            fr = cell(0, c + off, HEAD_BG)
            kw = {"wraplength": head_wrap} if head_wrap else {}
            ctk.CTkLabel(fr, text=str(h), font=F(size), text_color=HEAD_TX, anchor="w", justify="left",
                         **kw).pack(fill="both", expand=True, padx=12, pady=6)

        row_cells, boxes = [], []

        def select(i, fire=True):
            for j, (frs, cb) in enumerate(zip(row_cells, boxes)):
                on = j == i
                for fr in frs:
                    fr.configure(fg_color=SEL_BG if on else "#ffffff")
                if cb is not None:
                    if on:
                        cb.select()
                    else:
                        cb.deselect()
            if fire and on_pick:
                on_pick(i)

        for r, row in enumerate(rows):
            frs, cb = [], None
            if selectable:
                fr = cell(r + 1, 0, "#ffffff")
                cb = ctk.CTkCheckBox(fr, text="", width=26, checkbox_width=22, checkbox_height=22, corner_radius=6,
                                     border_width=2, fg_color=GREEN, hover_color="#16651e", border_color="#8fae8d",
                                     checkmark_color="#ffffff", command=lambda i=r: select(i))
                cb.pack(padx=14, pady=5)
                frs.append(fr)
            for c, v in enumerate(row):
                fr = cell(r + 1, c + off, "#ffffff")
                txt = str(v)
                num = re.fullmatch(r"-?\d+(\.\d+)?", txt) is not None  # angka rata kanan seperti di web
                lb = ctk.CTkLabel(fr, text=txt, font=F(size), text_color=CELL_TX,
                                  anchor="e" if num else "w", justify="right" if num else "left")
                lb.pack(fill="both", expand=True, padx=12, pady=6)
                frs.append(fr)
                if selectable:
                    fr.bind("<Button-1>", lambda _e, i=r: select(i))
                    lb.bind("<Button-1>", lambda _e, i=r: select(i))
            row_cells.append(frs)
            boxes.append(cb)
        return select

    # ---------- Mulai Analisis ----------
    def page_analisis(self, p):
        self.back_btn(p)
        self.page_title(p, "Mulai Analisis", I_CAMERA)
        self.caption(p, "Pilih foto daun singkong dari perangkat atau ambil gambar menggunakan kamera.")
        row = ctk.CTkFrame(p, fg_color="transparent")
        row.pack(fill="x", pady=6)
        row.grid_columnconfigure((0, 1), weight=1, uniform="a")
        left = self.card(row)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.preview = ctk.CTkLabel(left, text="Belum ada foto\n\nPilih foto atau ambil foto dengan kamera di bawah", width=340, height=340,
                                    corner_radius=14, fg_color="#e8efe9", text_color=MUTED, font=F(14))
        self.preview.pack(padx=16, pady=(16, 10))
        btns = ctk.CTkFrame(left, fg_color="transparent")
        btns.pack(fill="x", padx=16, pady=(0, 16))
        btns.grid_columnconfigure((0, 1), weight=1, uniform="pb")
        ctk.CTkButton(btns, text="  Pilih Foto", image=self.ico(I_IMAGE, 22, "#ffffff", 2.0), compound="left", height=42,
                      corner_radius=12, fg_color=GREEN, hover_color="#16651e", font=F(15, True),
                      command=self.open_image).grid(row=0, column=0, sticky="ew", padx=(0, 5))
        ctk.CTkButton(btns, text="  Ambil Foto (Kamera)", image=self.ico(I_CAMERA, 22, "#ffffff", 2.0), compound="left",
                      height=42, corner_radius=12, fg_color=GREEN, hover_color="#16651e", font=F(15, True),
                      command=self.open_camera).grid(row=0, column=1, sticky="ew", padx=(5, 0))
        right = ctk.CTkFrame(row, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        self.info_box = self.soft(right)
        self.info_box.pack(fill="x")
        self.info_title = ctk.CTkLabel(self.info_box, text="", font=F(18, True), text_color=TEXT, anchor="w")
        self.info_title.pack(fill="x", padx=16, pady=(12, 0))
        self.info_body = ctk.CTkLabel(self.info_box, text="", font=F(13), text_color=TEXT, anchor="w", justify="left",
                                      wraplength=self.wrap_px() // 2 - 40)
        self.info_body.pack(fill="x", padx=16, pady=(2, 12))
        self.refresh_info()
        ctk.CTkLabel(right, text="Pilih varian model AI", font=F(13), text_color=MUTED, anchor="w").pack(fill="x", pady=(12, 2))
        self.model_menu = ctk.CTkOptionMenu(right, values=list(MODEL_LABEL.values()), height=36, font=F(13),
                                            dropdown_font=F(13), fg_color="#ffffff", button_color=GREEN,
                                            button_hover_color="#16651e", text_color=TEXT, dropdown_text_color=TEXT,
                                            dropdown_fg_color="#ffffff", command=self.on_model_menu)
        self.model_menu.set(MODEL_LABEL[self.model_choice])
        self.model_menu.pack(fill="x")
        self.model_box_holder = ctk.CTkFrame(right, fg_color="transparent")
        self.model_box_holder.pack(fill="x")
        self.model_info(self.model_box_holder, self.model_choice)
        self.model_compare(right)
        self.detect_btn = ctk.CTkButton(right, text="DETEKSI PENYAKIT", height=45, corner_radius=13, fg_color=BTN,
                                        hover_color=BTN_HOVER, text_color="#ffffff", font=F(14), command=self.detect)
        self.detect_btn.pack(fill="x", pady=(10, 0))
        if self.img is not None:
            self.show_preview(self.img)
        else:
            tips = self.soft(p)
            tips.pack(fill="x", pady=(14, 8))
            head = ctk.CTkFrame(tips, fg_color="transparent")
            head.pack(fill="x", padx=16, pady=(12, 2))
            ctk.CTkLabel(head, text="", image=self.ico(I_BULB, 26, "#2e8b3e", 1.9)).pack(side="left", padx=(0, 8))
            ctk.CTkLabel(head, text="Tips mengambil foto", font=F(17, True), text_color=TEXT).pack(side="left")
            for t in ("Pastikan daun singkong menjadi objek utama.", "Gunakan pencahayaan yang cukup.",
                      "Hindari foto yang buram atau terlalu jauh.", "Jika ada gejala, pastikan bagian tersebut terlihat jelas."):
                ctk.CTkLabel(tips, text="\u2022  " + t, font=F(14), text_color=TEXT, anchor="w").pack(fill="x", padx=24, pady=1)
            ctk.CTkLabel(tips, text="", height=6).pack()

    def refresh_info(self):
        if self.img is None:
            self.info_title.configure(text="Belum ada foto")
            self.info_body.configure(text="Pilih foto daun singkong yang jelas, tidak terlalu gelap, dan fokus.")
        else:
            self.info_title.configure(text="Foto berhasil dipilih")
            self.info_body.configure(text=f"Ukuran gambar: {self.img.width} \u00d7 {self.img.height} piksel\n"
                                          "Pastikan daun terlihat jelas dan gejala penyakit tidak tertutup.")

    def on_model_menu(self, label):
        self.model_choice = LABEL_TO_KEY[label]
        for w in self.model_box_holder.winfo_children():
            w.destroy()
        self.model_info(self.model_box_holder, self.model_choice)

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Gambar", "*.jpg *.jpeg *.png")])
        if not path:
            return
        try:
            self.img = Image.open(path).convert("RGB")
        except Exception as exc:
            messagebox.showerror("Gagal membaca gambar", str(exc))
            return
        self.show_preview(self.img)
        self.refresh_info()

    def open_camera(self):
        try:
            import cv2
        except ImportError:
            if not messagebox.askyesno(
                    "Kamera belum tersedia",
                    "Fitur kamera membutuhkan paket opencv-python.\n\n"
                    "Instal sekarang secara otomatis? (butuh internet, sekitar 1 menit)"):
                return
            self._install_cv2()
            return
        CameraDialog(self, cv2)

    def _install_cv2(self):
        import subprocess, threading
        win = ctk.CTkToplevel(self)
        win.title("Memasang kamera")
        win.geometry("360x110")
        win.resizable(False, False)
        win.transient(self)
        ctk.CTkLabel(win, text="Sedang memasang opencv-python...\nJangan tutup aplikasi.",
                     font=ctk.CTkFont(size=14)).pack(expand=True, pady=20)
        result = {}

        def work():
            try:
                r = subprocess.run([sys.executable, "-m", "pip", "install", "opencv-python"],
                                   capture_output=True, text=True)
                result["ok"] = r.returncode == 0
                result["err"] = (r.stderr or r.stdout)[-400:]
            except Exception as e:
                result["ok"] = False
                result["err"] = str(e)

        t = threading.Thread(target=work, daemon=True)
        t.start()

        def poll():
            if t.is_alive():
                self.after(300, poll)
                return
            win.destroy()
            if result.get("ok"):
                import importlib
                importlib.invalidate_caches()
                try:
                    import cv2
                    CameraDialog(self, cv2)
                except ImportError:
                    messagebox.showinfo("Selesai", "Terpasang. Tutup lalu buka aplikasi lagi.")
            else:
                messagebox.showerror("Gagal memasang",
                                     "Pasang manual di terminal:\n%s -m pip install opencv-python\n\n%s"
                                     % (sys.executable, result.get("err", "")))
        self.after(300, poll)

    def show_preview(self, im):
        self.set_fixed_image(self.preview, im, 340, 340)

    # ---------- inferensi ----------
    def get_model(self, n):
        if n not in self.cache:
            self.cache[n] = Classifier(MODELS[n])
        return self.cache[n]

    def infer(self, n, img):
        clf = self.get_model(n)
        clf.predict(img)  # warm-up
        t = time.perf_counter()
        probs = clf.predict(img)
        return probs, (time.perf_counter() - t) * 1000

    def detect(self):
        if self.img is None:
            messagebox.showinfo("Belum ada foto", "Pilih foto daun singkong terlebih dahulu.")
            return
        n = self.model_choice
        if not model_exists(n):
            messagebox.showerror("Model tidak ditemukan", f"Model {n} tidak ditemukan di folder models.")
            return
        self.detect_btn.configure(text="Menganalisis...", state="disabled")
        self.update_idletasks()
        try:
            probs, ms = self.infer(n, self.img)
            idx = int(probs.argmax())
            key = CLASS_NAMES[idx]
            result = {
                "waktu": datetime.now().strftime("%d-%m-%Y %H:%M:%S"), "model": n, "kelas": key,
                "nama": disease_name(key), "confidence": float(probs[idx]),
                "probs": [float(v) for v in probs], "latency": float(ms), "image": self.img.copy(),
            }
            self.last_result = result
            add_history(result.copy())
        except Exception as exc:
            self.detect_btn.configure(text="DETEKSI PENYAKIT", state="normal")
            messagebox.showerror("Terjadi kesalahan", f"Terjadi kesalahan saat menjalankan model:\n{exc}")
            return
        self.show("Hasil Deteksi")

    # ---------- Hasil Deteksi ----------
    def page_hasil(self, p):
        r = self.last_result
        self.back_btn(p, "Mulai Analisis", "Kembali ke Analisis")
        if r is None:
            self.caption(p, "Belum ada hasil analisis. Silakan pilih foto terlebih dahulu.")
            ctk.CTkButton(p, text="Mulai Analisis", height=38, corner_radius=12, fg_color=BTN, hover_color=BTN_HOVER, font=F(14),
                          command=lambda: self.show("Mulai Analisis")).pack(anchor="w")
            return
        key = r["kelas"]
        d = INFO[key]
        color = d.get("warna", "#16834a")
        self.page_title(p, "Hasil Deteksi Penyakit", I_FLASK)
        self.caption(p, f"Waktu analisis: {r['waktu']}")
        row = ctk.CTkFrame(p, fg_color="transparent")
        row.pack(fill="x")
        row.grid_columnconfigure(0, weight=0)
        row.grid_columnconfigure(1, weight=1)
        left = ctk.CTkFrame(row, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nw", padx=(0, 28))
        self.res_img = ctk.CTkLabel(left, text="", corner_radius=14)
        self.res_img.pack(anchor="w")
        self.set_fixed_image(self.res_img, r["image"])
        self.res_cap = ctk.CTkLabel(left, text="Foto yang dianalisis", font=F(13), text_color=MUTED)
        self.res_cap.pack(pady=(4, 0))
        self.heat = ctk.CTkSwitch(left, text="Tampilkan area fokus model", font=F(14), text_color=TEXT,
                                  progress_color=GREEN, command=lambda: self.toggle_heat(r, key))
        self.heat.pack(anchor="w", pady=(10, 2))
        self.heat_msg = ctk.CTkLabel(left, text="", font=F(12), text_color=MUTED, anchor="w")
        self.heat_msg.pack(anchor="w")
        right = ctk.CTkFrame(row, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew")
        banner = ctk.CTkFrame(right, fg_color=color, corner_radius=20)
        banner.pack(fill="x")
        ctk.CTkLabel(banner, text="HASIL PREDIKSI MODEL", font=F(11, True), text_color="#ffffff").pack(anchor="w", padx=22, pady=(18, 0))
        ctk.CTkLabel(banner, text=r["nama"], font=F(26, True), text_color="#ffffff", anchor="w", justify="left",
                     wraplength=420).pack(anchor="w", padx=22)
        ctk.CTkLabel(banner, text=f"{r['confidence'] * 100:.1f}%", font=F(44, True), text_color="#ffffff").pack(anchor="w", padx=22)
        ctk.CTkLabel(banner, text="TINGKAT KEYAKINAN MODEL", font=F(11, True), text_color="#ffffff").pack(anchor="w", padx=22, pady=(0, 18))
        warn = cek_foto(r["probs"])
        low = warn is not None
        msg = ctk.CTkFrame(right, fg_color="#f3f6d3" if low else "#dcf2de", corner_radius=10)
        msg.pack(fill="x", pady=10)
        ctk.CTkLabel(msg, text=(warn if low
                                else "Model memiliki tingkat keyakinan yang cukup pada prediksi ini."),
                     font=F(13), text_color="#926c05" if low else "#177233", justify="left", anchor="w",
                     wraplength=430).pack(fill="x", padx=14, pady=10)
        mrow = ctk.CTkFrame(right, fg_color="transparent")
        mrow.pack(fill="x")
        mrow.grid_columnconfigure((0, 1, 2), weight=1, uniform="m")
        for c, (lab, val) in enumerate([("Varian", r["model"]), ("Latensi", f"{r['latency']:.1f} ms"),
                                        ("Ukuran model", f"{size_mb(r['model']):.2f} MB")]):
            m = self.card(mrow)
            m.grid(row=0, column=c, sticky="nsew", padx=4)
            ctk.CTkLabel(m, text=lab, font=F(12), text_color=MUTED).pack(anchor="w", padx=12, pady=(8, 0))
            ctk.CTkLabel(m, text=val, font=F(18, True), text_color=TEXT).pack(anchor="w", padx=12, pady=(0, 8))
        self.heading(right, "Probabilitas per kelas", 17)
        self.prob_chart(right, r["probs"])
        self.heading(p, "Gejala yang terkait")
        self.text_card(p, d.get("gejala", "-"))
        self.heading(p, "Saran penanganan")
        self.text_card(p, d.get("saran", "-"))
        self.caption(p, "Catatan: hasil AI merupakan informasi pendukung keputusan, bukan diagnosis final.", pady=(10, 6))
        ctk.CTkButton(p, text="  Analisis Foto Lain", image=self.ico(I_CAMERA, 22, "#ffffff", 2.0), compound="left",
                      height=40, corner_radius=12, fg_color=BTN, hover_color=BTN_HOVER, font=F(14),
                      command=lambda: self.show("Mulai Analisis")).pack(anchor="w", pady=(0, 16))

    def text_card(self, p, text):
        c = self.card(p)
        c.pack(fill="x", pady=(0, 4))
        ctk.CTkLabel(c, text=text, font=F(14), text_color=TEXT, justify="left", anchor="w",
                     wraplength=self.wrap_px() - 30).pack(fill="x", padx=18, pady=14)

    def set_label_image(self, label, pil, maxw):
        t = pil.copy()
        t.thumbnail((maxw, maxw))
        label.configure(image=self.pic(t, t.width, t.height), text="")

    def set_fixed_image(self, label, pil, w=520, h=390):
        """Tampilkan gambar di kotak ukuran tetap (4:3): diperbesar/dikecilkan sesuai kotak, tidak ada yang terpotong."""
        if not hasattr(pil, "convert"):
            pil = Image.fromarray(np.asarray(pil).astype("uint8"))
        fitted = ImageOps.pad(pil.convert("RGB"), (w * 2, h * 2), Image.LANCZOS, color=(226, 236, 224), centering=(0.5, 0.5))
        label.configure(image=self.pic(fitted, w, h), text="", width=w, height=h)

    def toggle_heat(self, r, key):
        if not self.heat.get():
            self.heat_msg.configure(text="")
            self.res_cap.configure(text="Foto yang dianalisis")
            self.set_fixed_image(self.res_img, r["image"])
            return
        self.heat_msg.configure(text="Menghitung area fokus model...")
        self.update_idletasks()
        try:
            base, heat = occlusion_map(self.get_model(r["model"]), r["image"], CLASS_NAMES.index(key))
            focus = overlay(base, heat)
            if not hasattr(focus, "resize"):
                focus = Image.fromarray(np.asarray(focus).astype("uint8"))
            self.set_fixed_image(self.res_img, focus.convert("RGB").resize(r["image"].size, Image.LANCZOS))
            self.res_cap.configure(text="Area fokus model (bagian yang memengaruhi keputusan)")
            self.heat_msg.configure(text="Area berwarna menunjukkan bagian gambar yang memengaruhi keputusan model.")
        except Exception as exc:
            self.heat_msg.configure(text=f"Visualisasi area fokus tidak dapat ditampilkan: {exc}")

    # ---------- Informasi Daun ----------
    def page_info(self, p):
        self.back_btn(p)
        self.page_title(p, "Informasi Daun Singkong", I_BOOK)
        self.caption(p, "Kenali beberapa kelas yang digunakan oleh model Cassava Leaf Doctor. "
                        "Informasi gejala dan saran berikut diambil dari basis informasi aplikasi.")
        grid = ctk.CTkFrame(p, fg_color="transparent")
        grid.pack(fill="x")
        grid.grid_columnconfigure((0, 1), weight=1, uniform="i")
        for i, key in enumerate(CLASS_NAMES):
            color = INFO[key].get("warna", GREEN)
            c = self.card(grid)
            c.grid(row=i // 2, column=i % 2, sticky="nsew", padx=6, pady=6)
            ctk.CTkFrame(c, height=5, fg_color=color, corner_radius=0).pack(fill="x", padx=14, pady=(1, 0))
            ctk.CTkLabel(c, text="", image=self.ico(LEAF, 30, color, 1.8)).pack(anchor="w", padx=18, pady=(12, 0))
            ctk.CTkLabel(c, text=disease_name(key), font=F(17, True), text_color="#173d27", anchor="w").pack(fill="x", padx=18)
            ctk.CTkLabel(c, text=INFO[key].get("gejala", "Informasi gejala belum tersedia."), font=F(13),
                         text_color="#64746a", justify="left", anchor="w",
                         wraplength=self.wrap_px() // 2 - 50).pack(fill="x", padx=18, pady=(6, 16))
        info = self.soft(p)
        info.pack(fill="x", pady=(10, 14))
        ctk.CTkLabel(info, text="Gunakan hasil analisis sebagai pendukung pengamatan. Untuk kepastian kondisi tanaman, "
                                "lakukan pemeriksaan langsung.", font=F(13), text_color=TEXT, justify="left", anchor="w",
                     wraplength=self.wrap_px() - 30).pack(fill="x", padx=16, pady=12)

    # ---------- Riwayat ----------
    def page_riwayat(self, p):
        self.back_btn(p)
        self.page_title(p, "Riwayat Analisis", I_HISTORY)
        self.caption(p, "Riwayat tersimpan sampai Anda menghapusnya. Klik satu baris (atau centang kotak di kiri) "
                        "untuk melihat foto dan detailnya.")
        items = load_history()
        if not items:
            box = self.soft(p)
            box.pack(fill="x", pady=6)
            ctk.CTkLabel(box, text="Belum ada riwayat analisis. Hasil deteksi yang berhasil akan muncul di halaman ini.",
                         font=F(14), text_color=TEXT, anchor="w").pack(fill="x", padx=16, pady=14)
            return
        shown = items[:100]  # batasi 100 baris terbaru supaya halaman tetap ringan
        rows = [[it["waktu"], it["nama"], f"{it['confidence'] * 100:.1f}%", it["model"], f"{it['latency']:.1f} ms"]
                for it in shown]
        detail = ctk.CTkFrame(p, fg_color="transparent", corner_radius=0)
        select = self.grid_table(
            p, ["Waktu", "Hasil Prediksi", "Keyakinan", "Model", "Latensi"], rows,
            selectable=True, weights=[3, 5, 2, 2, 2],
            on_pick=lambda i: self.hist_detail(detail, shown[i]),
        )
        if len(items) > len(shown):
            self.caption(p, f"Menampilkan {len(shown)} analisis terbaru dari {len(items)} riwayat.", pady=(0, 4))
        self.heading(p, "Lihat detail riwayat", 20)
        self.caption(p, "Menampilkan analisis terbaru. Klik baris lain pada tabel untuk berpindah.", pady=(0, 8))
        detail.pack(fill="x", pady=(0, 8))
        select(0)
        ctk.CTkButton(p, text="Hapus seluruh riwayat", height=38, corner_radius=12, fg_color=BTN,
                      hover_color=BTN_HOVER, font=F(14), command=self.confirm_clear).pack(anchor="w", pady=(10, 16))

    def kv(self, parent, key, val):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(anchor="w", pady=(10, 0))
        ctk.CTkLabel(row, text=key + " ", font=F(14), text_color=TEXT).pack(side="left")
        ctk.CTkLabel(row, text=val, font=F(14, True), text_color=TEXT).pack(side="left")

    def metric(self, parent, col, label, value):
        m = self.card(parent)
        m.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 8, 0))
        ctk.CTkLabel(m, text=label, font=F(12), text_color=MUTED, anchor="w").pack(fill="x", padx=16, pady=(12, 0))
        ctk.CTkLabel(m, text=value, font=F(30), text_color=TEXT, anchor="w").pack(fill="x", padx=16, pady=(0, 12))

    def prob_chart(self, parent, probs, height=252):
        """Grafik batang probabilitas per kelas seperti di web: urut dari terbesar, warna tiap kelas,
        ujung batang membulat, sumbu 0-100 dengan judul 'Probabilitas (%)'."""
        card = ctk.CTkFrame(parent, fg_color="#ffffff", corner_radius=0)
        card.pack(fill="x", pady=(4, 8))
        cv = tk.Canvas(card, height=height, bg="#ffffff", highlightthickness=0)
        cv.pack(fill="x")

        def bar(x0, y0, x1, y1, col, rad=7):
            if x1 - x0 <= rad * 2:
                cv.create_rectangle(x0, y0, x1, y1, fill=col, outline="")
                return
            cv.create_rectangle(x0, y0, x1 - rad, y1, fill=col, outline="")
            cv.create_rectangle(x1 - rad, y0 + rad, x1, y1 - rad, fill=col, outline="")
            cv.create_arc(x1 - 2 * rad, y0, x1, y0 + 2 * rad, start=0, extent=90, fill=col, outline=col, style="pieslice")
            cv.create_arc(x1 - 2 * rad, y1 - 2 * rad, x1, y1, start=270, extent=90, fill=col, outline=col, style="pieslice")

        def redraw(_e=None):
            cv.delete("all")
            w = max(300, cv.winfo_width())
            l, r, t, b = 64, 16, 10, 48
            order = sorted(range(len(CLASS_NAMES)), key=lambda i: -probs[i])
            rowh = (height - t - b) / float(len(order))
            for v in range(0, 101, 5):
                x = l + (w - l - r) * v / 100.0
                cv.create_line(x, t, x, height - b, fill="#e9ece8")
                cv.create_text(x, height - b + 12, text=str(v), fill=MUTED, font=(FONT, 9))
            cv.create_text(l + (w - l - r) / 2.0, height - 12, text="Probabilitas (%)", fill=TEXT, font=(FONT, 10, "bold"))
            for k, i in enumerate(order):
                c = CLASS_NAMES[i]
                y0, y1 = t + rowh * k + rowh * 0.10, t + rowh * (k + 1) - rowh * 0.10
                cv.create_text(l - 8, (y0 + y1) / 2, text=c, anchor="e", fill=MUTED, font=(FONT, 10))
                x1 = l + (w - l - r) * max(0.0, min(1.0, float(probs[i])))
                bar(l, y0, max(l + 2, x1), y1, INFO[c].get("warna", GREEN))

        cv.bind("<Configure>", redraw)

    def hist_detail(self, box, it):
        for w in box.winfo_children():
            w.destroy()
        PW, PH = 460, 345  # kotak foto tetap: semua riwayat tampil dengan ukuran sama
        box.grid_columnconfigure(0, weight=0)
        box.grid_columnconfigure(1, weight=1)
        left = ctk.CTkFrame(box, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nw", padx=(0, 28))
        fitted = ImageOps.pad(it["image"], (PW * 2, PH * 2), Image.LANCZOS, color=(226, 236, 224), centering=(0.5, 0.5))
        lb = ctk.CTkLabel(left, text="", image=self.pic(fitted, PW, PH), width=PW, height=PH)
        lb.pack(anchor="w")
        ctk.CTkLabel(left, text=it["waktu"], font=F(13), text_color=MUTED).pack(pady=(4, 0))
        right = ctk.CTkFrame(box, fg_color="transparent")
        right.grid(row=0, column=1, sticky="new")
        ctk.CTkLabel(right, text=it["nama"], font=F(26), text_color=TEXT, anchor="w", justify="left",
                     wraplength=self.wrap_px() // 2).pack(fill="x", pady=(14, 8))
        mrow = ctk.CTkFrame(right, fg_color="transparent")
        mrow.pack(fill="x")
        mrow.grid_columnconfigure((0, 1), weight=1, uniform="mm")
        self.metric(mrow, 0, "Keyakinan model", f"{it['confidence'] * 100:.1f}%")
        self.metric(mrow, 1, "Latensi", f"{it['latency']:.1f} ms")
        self.kv(right, "Model:", it["model"])
        self.kv(right, "Waktu:", it["waktu"])
        self.heading(right, "Probabilitas per kelas", 19)
        self.prob_chart(right, it["probs"])

    def confirm_clear(self):
        if messagebox.askyesno("Hapus seluruh riwayat?",
                               "Semua riwayat analisis beserta foto yang tersimpan akan dihapus permanen dan tidak bisa dikembalikan."):
            clear_history()
            self.show("Riwayat Analisis")

    # ---------- Evaluasi ----------
    def table(self, p, df, size=12):
        """Tabel DataFrame dengan garis pemisah (dipakai di halaman Evaluasi Model)."""
        def _f(v):
            return f"{v:g}" if isinstance(v, (float, np.floating)) else str(v)
        rows = [[_f(v) for v in row] for row in df.itertuples(index=False)]
        self.grid_table(p, [str(h) for h in df.columns], rows, size=size + 1, head_wrap=110)

    def line_chart(self, parent, series, height=230):
        cv = tk.Canvas(parent, height=height, bg="#ffffff", highlightthickness=0)
        cv.pack(fill="x", padx=10, pady=6)

        def redraw(_e=None):
            cv.delete("all")
            w = max(300, cv.winfo_width())
            l, r, t, b = 48, 16, 16, 44
            vals = [v for s in series.values() for v in s[0]]
            if not vals:
                return
            lo, hi = min(vals), max(vals)
            pad = (hi - lo) * 0.08 or 0.1
            lo, hi = lo - pad, hi + pad
            n = max(len(s[0]) for s in series.values())
            for i in range(5):
                yy = t + (height - t - b) * i / 4.0
                cv.create_line(l, yy, w - r, yy, fill="#e6ece4")
                cv.create_text(l - 6, yy, text=f"{hi - (hi - lo) * i / 4.0:.2f}", anchor="e", fill=MUTED, font=(FONT, 9))
            for name, (ys, col) in series.items():
                pts = []
                for i, v in enumerate(ys):
                    xx = l + (w - l - r) * (i / max(1, n - 1))
                    pts += [xx, t + (height - t - b) * (1 - (v - lo) / (hi - lo))]
                if len(pts) >= 4:
                    cv.create_line(*pts, fill=col, width=2, smooth=False)
            for i in range(0, n, max(1, n // 9)):
                cv.create_text(l + (w - l - r) * (i / max(1, n - 1)), height - b + 12, text=str(i + 1), fill=MUTED, font=(FONT, 9))
            x = l
            for name, (ys, col) in series.items():
                cv.create_line(x, height - 12, x + 18, height - 12, fill=col, width=3)
                cv.create_text(x + 24, height - 12, text=name, anchor="w", fill=TEXT, font=(FONT, 10))
                x += 110

        cv.bind("<Configure>", redraw)

    def page_evaluasi(self, p):
        self.back_btn(p)
        self.page_title(p, "Evaluasi dan Perbandingan Model", I_CHART)
        self.caption(p, "Perbandingan performa model FP32, FP16, dan Int8.")
        self.explain(p, "Cara membaca halaman ini",
                     "Halaman ini menunjukkan seberapa baik AI mengenali penyakit daun singkong, dan membandingkan tiga "
                     "versinya. FP32, FP16, dan Int8 adalah model yang sama dengan ukuran file berbeda. Akurasinya hampir "
                     "sama, yang paling berbeda adalah ukuran, kecepatan, dan pemakaian memori.")
        bench = os.path.join(EVAL, "benchmark_final.csv")
        self.heading(p, "Benchmark model")
        self.caption(p, "Accuracy: persentase tebakan yang benar. Macro-F1: nilai rata-rata untuk semua kelas penyakit "
                        "(0 sampai 1, makin tinggi makin baik). Latensi: waktu untuk memproses satu foto (makin kecil makin "
                        "cepat). Ukuran dan RAM: makin kecil makin ringan. Sama dgn FP32: seberapa mirip hasilnya dengan FP32.")
        if os.path.isfile(bench):
            try:
                self.table(p, pd.read_csv(bench))
            except Exception as exc:
                self.caption(p, f"Gagal membaca benchmark: {exc}")
        else:
            self.caption(p, "File evaluation/benchmark_final.csv tidak ditemukan.")
        self.heading(p, "Precision, Recall, dan F1 per penyakit")
        self.caption(p, "Precision: dari semua foto yang ditebak sebagai penyakit ini, berapa persen yang benar. Recall: dari semua foto yang memang penyakit ini, berapa persen yang berhasil ditemukan AI. F1-Score: gabungan keduanya (0 sampai 1, makin tinggi makin baik). Dihitung dari confusion matrix model FP32.")
        self.table(p, class_report())
        row = ctk.CTkFrame(p, fg_color="transparent")
        row.pack(fill="x")
        row.grid_columnconfigure((0, 1), weight=1, uniform="e")
        a = ctk.CTkFrame(row, fg_color="transparent")
        a.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        b = ctk.CTkFrame(row, fg_color="transparent")
        b.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self.heading(a, "Confusion Matrix")
        ctk.CTkLabel(a, text="Setiap baris adalah penyakit yang sebenarnya, setiap kolom adalah tebakan AI. Angka di diagonal "
                             "(dari kiri atas ke kanan bawah) adalah tebakan yang benar. Angka di luar diagonal adalah kesalahan, "
                             "misalnya satu penyakit yang tertukar dengan penyakit lain.",
                     font=F(13), text_color=MUTED, justify="left", anchor="w", wraplength=self.wrap_px() // 2 - 20).pack(fill="x", pady=(0, 6))
        cm = os.path.join(EVAL, "confusion_matrix_v2.png")
        if os.path.isfile(cm):
            try:
                im = Image.open(cm).convert("RGB")
                holder = self.card(a)
                holder.pack(fill="x")
                lb = ctk.CTkLabel(holder, text="")
                lb.pack(padx=8, pady=8)
                w = max(300, self.wrap_px() // 2 - 40)
                lb.configure(image=self.pic(im, w))
            except Exception as exc:
                self.caption(a, f"Gagal membuka confusion matrix: {exc}")
        else:
            self.caption(a, "confusion_matrix_v2.png tidak ditemukan.")
        self.heading(b, "Kurva Training")
        ctk.CTkLabel(b, text="Proses belajar AI tiap putaran (epoch). tr = data latihan, val = data uji. F1: makin tinggi makin "
                             "baik. Loss: makin rendah makin baik. Kalau garis val jauh tertinggal dari garis tr, berarti AI "
                             "terlalu menghafal data latihan.", font=F(13), text_color=MUTED, justify="left", anchor="w",
                     wraplength=self.wrap_px() // 2 - 20).pack(fill="x", pady=(0, 6))
        hp = os.path.join(EVAL, "history_v2.json")
        if os.path.isfile(hp):
            try:
                with open(hp, "r", encoding="utf-8") as f:
                    hd = pd.DataFrame(json.load(f))
                for pair, title in ((("tr_f1", "val_f1"), "F1"), (("tr_loss", "val_loss"), "Loss")):
                    if set(pair).issubset(hd.columns):
                        box = self.card(b)
                        box.pack(fill="x", pady=(0, 8))
                        ctk.CTkLabel(box, text=title, font=F(13, True), text_color=TEXT, anchor="w").pack(fill="x", padx=12, pady=(8, 0))
                        self.line_chart(box, {pair[0]: (list(hd[pair[0]]), "#0b6bcb"), pair[1]: (list(hd[pair[1]]), "#7cc4f0")})
            except Exception as exc:
                self.caption(b, f"Gagal membaca data training: {exc}")
        else:
            self.caption(b, "history_v2.json tidak ditemukan.")
        self.heading(p, "Ringkasan metrik pengujian")
        self.caption(p, "Akurasi ketiga versi hampir sama (selisih kurang dari 0,3 poin persen), sedangkan ukuran file Int8 paling kecil.")
        rows = [{"Model": n, "Accuracy": v[0], "Macro-F1": v[1], "Ukuran (MB)": round(size_mb(n), 2)} for n, v in METRIK.items()]
        self.table(p, pd.DataFrame(rows))

    # ---------- Pengaturan ----------
    def page_pengaturan(self, p):
        self.back_btn(p)
        self.page_title(p, "Pengaturan Aplikasi", I_GEAR)
        self.heading(p, "Pilihan model AI")
        self.caption(p, "FP32 merupakan model presisi penuh, sedangkan FP16 dan Int8 merupakan varian terkompresi.")
        self.set_var = ctk.StringVar(value=self.model_choice)
        holder = ctk.CTkFrame(p, fg_color="transparent")

        def choose():
            self.model_choice = self.set_var.get()
            for w in holder.winfo_children():
                w.destroy()
            self.model_info(holder, self.model_choice)

        for n in MODELS:
            ctk.CTkRadioButton(p, text=MODEL_LABEL[n], variable=self.set_var, value=n, font=F(14), text_color=TEXT,
                               fg_color=GREEN, hover_color="#16651e", command=choose).pack(anchor="w", pady=4)
        holder.pack(fill="x")
        self.model_info(holder, self.model_choice)
        self.model_compare(p)
        cols = ctk.CTkFrame(p, fg_color="transparent")
        cols.pack(fill="x", pady=8)
        cols.grid_columnconfigure((0, 1, 2), weight=1, uniform="s")
        for c, n in enumerate(MODELS):
            card = self.card(cols)
            card.grid(row=0, column=c, sticky="nsew", padx=5)
            ctk.CTkLabel(card, text=f"Model {n}", font=F(14, True), text_color=TEXT).pack(anchor="w", padx=14, pady=(12, 4))
            ok = model_exists(n)
            st = ctk.CTkFrame(card, fg_color="#e0f4e3" if ok else "#fde4e1", corner_radius=10)
            st.pack(fill="x", padx=14)
            ctk.CTkLabel(st, text="File model tersedia" if ok else "File model tidak ditemukan", font=F(13),
                         text_color="#1c6b1d" if ok else "#a3281b").pack(anchor="w", padx=10, pady=6)
            if ok:
                ctk.CTkLabel(card, text="Ukuran file", font=F(12), text_color=MUTED).pack(anchor="w", padx=14, pady=(8, 0))
                ctk.CTkLabel(card, text=f"{size_mb(n):.2f} MB", font=F(20, True), text_color=TEXT).pack(anchor="w", padx=14, pady=(0, 12))
            else:
                ctk.CTkLabel(card, text="", height=10).pack()
        self.heading(p, "Informasi sistem")
        box = self.soft(p)
        box.pack(fill="x")
        ctk.CTkLabel(box, text="Cassava Leaf Doctor", font=F(14, True), text_color=TEXT, anchor="w").pack(fill="x", padx=16, pady=(12, 0))
        ctk.CTkLabel(box, text="Sistem klasifikasi penyakit daun singkong berbasis MobileNetV2. Model dijalankan melalui "
                               "ONNX Runtime dan menyediakan varian FP32, FP16, serta Int8.", font=F(14), text_color=TEXT,
                     justify="left", anchor="w", wraplength=self.wrap_px() - 40).pack(fill="x", padx=16, pady=(2, 12))
        self.heading(p, "Catatan penggunaan")
        self.caption(p, "Hasil prediksi merupakan alat bantu pengamatan. Kualitas foto, pencahayaan, dan kondisi daun dapat "
                        "memengaruhi hasil klasifikasi.", pady=(0, 16))


if __name__ == "__main__":
    App().mainloop()