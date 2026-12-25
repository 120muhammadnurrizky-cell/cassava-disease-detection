import os
import sys
import time
import json
import base64
import urllib.parse
from datetime import datetime
try:
    from zoneinfo import ZoneInfo
    WIB = ZoneInfo("Asia/Jakarta")
except Exception:  # tzdata belum terpasang: pakai UTC+7 tetap
    from datetime import timezone, timedelta
    WIB = timezone(timedelta(hours=7))

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
from urllib.parse import quote
from PIL import Image, ImageOps

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from common.inference import Classifier, CLASS_NAMES
from common.info import INFO
from common.explain import occlusion_map, overlay
from common.quality import cek_foto


# =========================================================
# KONFIGURASI APLIKASI
# =========================================================
st.set_page_config(
    page_title="Cassava Leaf Doctor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="auto",
)

# ---------------- TEMA HIJAU LANGSUNG DARI KODE ----------------
# Warna utama Streamlit (centang tabel, toggle, radio, dll) dipaksa hijau dari sini,
# jadi tidak bergantung pada file .streamlit/config.toml (di web/deploy file itu sering tidak terbaca).
def _force_green_theme():
    try:
        from streamlit import config as _cfg
        wanted = {"theme.primaryColor": "#0b5a22", "theme.base": "light"}
        changed = False
        for _k, _v in wanted.items():
            if _cfg.get_option(_k) != _v:
                _cfg.set_option(_k, _v)
                changed = True
        return changed
    except Exception:
        return False


# Tema dikirim ke browser di awal tiap proses; kalau baru saja diubah, ulang sekali supaya langsung berlaku.
if _force_green_theme() and not st.session_state.get("_theme_rerun"):
    st.session_state["_theme_rerun"] = True
    st.rerun()


MODELS = {
    "FP32": os.path.join(BASE, "models", "cassava_fp32_single.onnx"),
    "FP16": os.path.join(BASE, "models", "cassava_fp16.onnx"),
    "Int8": os.path.join(BASE, "models", "cassava_int8.onnx"),
}
EVAL = os.path.join(BASE, "evaluation")
ASSETS = os.path.join(BASE, "assets")
HERO_IMAGE = None  # dicari otomatis lewat find_asset (lihat bawah)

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

PAGES = [
    "Beranda",
    "Mulai Analisis",
    "Hasil Deteksi",
    "Informasi Daun",
    "Riwayat Analisis",
    "Evaluasi Model",
    "Pengaturan",
]


# =========================================================
# SESSION STATE
# =========================================================
if "nav_choice" not in st.session_state:
    st.session_state.nav_choice = "Beranda"

if "current_image" not in st.session_state:
    st.session_state.current_image = None

if "last_result" not in st.session_state:
    st.session_state.last_result = None

HISTORY_DIR = os.path.join(BASE, "riwayat_data")
HISTORY_FILE = os.path.join(HISTORY_DIR, "history.json")


def _migrate_old_history():
    """Pindahkan history.json lama (format satu-file) ke format satu-file-per-analisis."""
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            rows = json.load(f)
    except (OSError, ValueError):
        return
    for row in rows:
        if not isinstance(row, dict) or "file" not in row:
            continue
        path = os.path.join(HISTORY_DIR, os.path.splitext(row["file"])[0] + ".json")
        if not os.path.exists(path):
            try:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(row, f, ensure_ascii=False)
            except OSError:
                return
    try:
        os.replace(HISTORY_FILE, HISTORY_FILE + ".migrated")
    except OSError:
        pass


def load_history():
    """Baca semua riwayat (terbaru di atas). Hanya MEMBACA, tidak pernah menghapus apa pun."""
    if os.path.isfile(HISTORY_FILE):
        _migrate_old_history()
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
    """Tambah SATU analisis baru sebagai 2 file baru. Riwayat lama tidak disentuh."""
    os.makedirs(HISTORY_DIR, exist_ok=True)
    stem = datetime.now(WIB).strftime("%Y%m%d_%H%M%S_%f")
    item["file"] = stem + ".png"
    item["image"].save(os.path.join(HISTORY_DIR, item["file"]))
    row = {k: v for k, v in item.items() if k != "image"}
    tmp = os.path.join(HISTORY_DIR, stem + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(row, f, ensure_ascii=False)
    os.replace(tmp, os.path.join(HISTORY_DIR, stem + ".json"))


def clear_history():
    """Satu-satunya fungsi yang menghapus riwayat (hanya dipanggil dari tombol Hapus)."""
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


if "history" not in st.session_state:
    st.session_state.history = load_history()

if "model_choice" not in st.session_state:
    st.session_state.model_choice = "FP32"


# =========================================================
# CSS - DESAIN CASSAVA LEAF DOCTOR
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --green-dark: #07532f;
        --green: #16834a;
        --green-mid: #35a85c;
        --green-light: #e9f8e9;
        --text: #17251d;
        --muted: #68776d;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #f7fcf7 0%, #ffffff 55%, #eff9ef 100%);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(255,255,255,0.75);
    }

    .block-container {
        max-width: 1450px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e2eee3;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }

    .brand {
        text-align: center;
        padding: 10px 5px 22px;
        border-bottom: 1px solid #e5eee5;
        margin-bottom: 20px;
    }

    .brand-icon {
        font-size: 3.3rem;
        line-height: 1.1;
    }

    .brand-name {
        color: #07532f;
        font-size: 1.35rem;
        font-weight: 800;
        line-height: 1.15;
        margin-top: 8px;
    }

    .brand-sub {
        color: #78907e;
        font-size: .78rem;
        margin-top: 5px;
    }

    .side-note {
        background: linear-gradient(135deg, #effbea, #d9f4d6);
        border-radius: 18px;
        padding: 17px;
        color: #126337;
        font-weight: 700;
        margin-top: 25px;
        line-height: 1.5;
    }

    .hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(112deg, #07532f 0%, #16834a 52%, #76c96d 100%);
        border-radius: 25px;
        padding: 38px 42px;
        color: white;
        min-height: 300px;
        box-shadow: 0 14px 35px rgba(20, 105, 55, .17);
        margin-bottom: 22px;
    }

    .hero:after {
        content: "";
        position: absolute;
        right: 5%;
        top: 3%;
        font-size: 12rem;
        opacity: .16;
        transform: rotate(-18deg);
    }

    .hero-kicker {
        display: inline-block;
        background: rgba(255,255,255,.17);
        border: 1px solid rgba(255,255,255,.28);
        border-radius: 100px;
        padding: 7px 14px;
        font-size: .83rem;
        margin-bottom: 14px;
    }

    .hero h1 {
        color: white;
        font-size: clamp(2.2rem, 4vw, 3.5rem);
        line-height: 1.02;
        font-weight: 800;
        margin: 0 0 13px 0;
        letter-spacing: -1.5px;
    }

    .hero p {
        max-width: 690px;
        font-size: 1.06rem;
        line-height: 1.65;
        color: rgba(255,255,255,.94);
        margin-bottom: 18px;
    }

    .hero-tags span {
        display: inline-block;
        background: rgba(255,255,255,.16);
        border: 1px solid rgba(255,255,255,.25);
        padding: 7px 12px;
        border-radius: 100px;
        font-size: .77rem;
        margin: 3px 5px 3px 0;
    }

    .section-title {
        color: #123e27;
        font-size: 1.25rem;
        font-weight: 800;
        margin: 12px 0 12px;
    }

    .info-card {
        background: rgba(255,255,255,.94);
        border: 1px solid #e1eee1;
        border-radius: 20px;
        padding: 22px;
        height: 100%;
        box-shadow: 0 5px 18px rgba(28, 92, 47, .045);
    }

    .disease-card {
        background: linear-gradient(145deg, #f0fbed, #e0f5df);
        border: 1px solid #d9efd8;
        border-radius: 20px;
        padding: 22px;
        height: 100%;
    }

    .feature-card {
        background: white;
        border: 1px solid #deeddf;
        border-radius: 17px;
        padding: 18px;
        min-height: 118px;
        box-shadow: 0 4px 15px rgba(28, 92, 47, .04);
    }

    .feature-icon {
        font-size: 1.8rem;
        margin-bottom: 8px;
    }

    .soft-panel {
        background: #f1faef;
        border: 1px solid #deefdc;
        border-radius: 18px;
        padding: 18px 20px;
    }

    .result-card {
        border-radius: 20px;
        padding: 24px;
        color: white;
        box-shadow: 0 8px 22px rgba(0,0,0,.10);
        margin-bottom: 15px;
    }

    .result-card h2 {
        color: white;
        font-size: 1.55rem;
        margin: 7px 0;
    }

    .result-confidence {
        font-size: 2.7rem;
        font-weight: 800;
        line-height: 1.1;
    }

    .small-label {
        font-size: .76rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        opacity: .88;
        font-weight: 700;
    }

    div.stButton > button {
        border-radius: 13px;
        border: 1px solid #16834a;
        background: linear-gradient(100deg, #086035, #16834a);
        color: white;
        font-weight: 700;
        padding: .65rem 1.15rem;
        transition: .2s ease;
    }

    div.stButton > button:hover {
        border-color: #0b693a;
        background: #0b693a;
        color: white;
        transform: translateY(-1px);
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e3eee3;
        padding: 13px 15px;
        border-radius: 15px;
    }

    .footer {
        color: #829287;
        text-align: center;
        font-size: .78rem;
        padding-top: 25px;
    }

    @media (max-width: 800px) {
        .hero { padding: 27px 23px; }
        .hero:after { font-size: 7rem; right: 0; top: 20%; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# FUNGSI PENDUKUNG
# =========================================================
@st.cache_resource
def load_classifier(path):
    return Classifier(path)


def model_exists(name):
    return os.path.isfile(MODELS[name])


def infer(name, img):
    path = MODELS[name]
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File model tidak ditemukan: {path}")

    clf = load_classifier(path)
    clf.predict(img)  # warm-up
    start = time.perf_counter()
    probs = clf.predict(img)
    latency = (time.perf_counter() - start) * 1000
    return probs, latency


def size_mb(name):
    path = MODELS[name]
    return os.path.getsize(path) / 1_000_000 if os.path.isfile(path) else 0


def prob_chart(probs):
    df = pd.DataFrame({
        "Kelas": CLASS_NAMES,
        "Probabilitas (%)": [float(p) * 100 for p in probs],
    })
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=7, height=24)
        .encode(
            x=alt.X(
                "Probabilitas (%):Q",
                scale=alt.Scale(domain=[0, 100]),
                title="Probabilitas (%)",
            ),
            y=alt.Y("Kelas:N", sort="-x", title=None, axis=alt.Axis(labelLimit=300, labelPadding=10, labelOverlap=False)),
            color=alt.Color(
                "Kelas:N",
                legend=None,
                scale=alt.Scale(
                    domain=CLASS_NAMES,
                    range=[INFO[c]["warna"] for c in CLASS_NAMES],
                ),
            ),
            tooltip=["Kelas", alt.Tooltip("Probabilitas (%):Q", format=".1f")],
        )
        .properties(height=210, padding={"left": 16, "right": 10, "top": 5, "bottom": 5})
    )


def model_info_box(name):
    """Penjelasan singkat varian yang sedang dipilih (bahasa awam)."""
    acc = METRIK[name][0] * 100
    sz = size_mb(name)
    size_txt = f"{sz:.2f} MB" if sz else "file tidak ditemukan"
    st.markdown(
        '<div class="soft-panel" style="margin:.4rem 0 .6rem;font-size:.92rem;line-height:1.55;">'
        f"<b>{MODEL_LABEL[name]}</b><br>{MODEL_DESC[name]}<br>"
        f'<span style="color:#35513f;">Ukuran file: <b>{size_txt}</b> &nbsp;·&nbsp; '
        f"Akurasi pada data uji: <b>{acc:.1f}%</b></span></div>",
        unsafe_allow_html=True,
    )


def model_compare():
    """Penjelasan 'Apa bedanya?' untuk pengguna awam."""
    with st.expander("Apa bedanya FP32, FP16, dan Int8?"):
        st.markdown(
            "Ketiganya adalah **versi dari model AI yang sama**. Akurasinya **hampir sama** "
            "(selisih kurang dari 0,3 poin persen pada data uji), yang paling berbeda adalah "
            "**ukuran file**. Kalau bingung, pilih **FP32**."
        )
        rows = []
        for n in MODELS:
            sz = size_mb(n)
            rows.append({
                "Varian": n,
                "Cocok untuk": MODEL_FOR[n],
                "Ukuran file": f"{sz:.2f} MB" if sz else "-",
                "Akurasi uji": f"{METRIK[n][0] * 100:.1f}%",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("Akurasi uji = persentase tebakan yang benar pada data pengujian.")


def explain_box(title, body):
    """Kotak penjelasan singkat (bahasa awam) untuk halaman Evaluasi Model."""
    st.markdown(
        '<div class="soft-panel" style="margin:.2rem 0 .9rem;font-size:.92rem;line-height:1.6;">'
        "<b>" + title + "</b><br>" + body + "</div>",
        unsafe_allow_html=True,
    )


def fixed_photo(img, size=(800, 600)):
    """Masukkan foto ke kotak 4:3 berukuran tetap (sisa ruang diisi warna lembut),
    jadi semua foto di Riwayat tampil dengan ukuran yang sama dan tidak ada bagian daun yang terpotong."""
    return ImageOps.pad(img.convert("RGB"), size, Image.LANCZOS, color=(226, 236, 224), centering=(0.5, 0.5))


def reset_photo():
    """Kosongkan foto & kamera supaya analisis baru dimulai dari kotak kosong."""
    st.session_state.photo_bytes = None
    st.session_state.photo_source = "upload"
    st.session_state.pick_n = st.session_state.get("pick_n", 0) + 1
    st.session_state.current_image = None


def go_to(page):
    if page == "Mulai Analisis":
        reset_photo()  # tiap masuk halaman ini = analisis baru, foto lama dihapus
    st.session_state.nav_choice = page
    st.session_state.close_sidebar = True


def back_button(target="Beranda", label="Kembali ke Beranda"):
    """Tombol kembali sengaja dihilangkan (sama seperti versi desktop). Fungsi dibiarkan agar pemanggilnya tidak error."""
    return


def info_box(text):
    """Kotak info hijau lembut (sama dengan versi desktop), pengganti st.info yang biru."""
    st.markdown('<div class="soft-panel" style="margin:.3rem 0 .8rem;">' + text + '</div>', unsafe_allow_html=True)


# Popup konfirmasi (st.dialog di Streamlit baru, experimental_dialog di versi lama)
_dialog = getattr(st, "dialog", None) or getattr(st, "experimental_dialog", None)


def _confirm_delete_body():
    st.markdown(
        "Semua riwayat analisis beserta foto yang tersimpan akan dihapus **permanen** "
        "dan tidak bisa dikembalikan."
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Batal", key="del_cancel", use_container_width=True):
            st.rerun()
    with c2:
        if st.button("Ya, Hapus", key="del_confirm", type="primary", use_container_width=True):
            st.session_state.history = []
            clear_history()
            st.session_state.history_deleted = True
            st.rerun()


if _dialog is not None:
    confirm_delete_history = _dialog("Hapus seluruh riwayat?")(_confirm_delete_body)
else:
    def confirm_delete_history():
        # fallback untuk Streamlit lama yang belum punya dialog
        st.session_state.confirm_delete_inline = True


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


def show_disease_card(key):
    detail = INFO[key]
    color = detail.get("warna", "#16834a")
    st.markdown(
        f"""
        <div class="info-card" style="border-top:5px solid {color};">
            <div>{icon(LEAF, 30, color)}</div>
            <div style="font-size:1.05rem;font-weight:800;color:#173d27;">
                {disease_name(key)}
            </div>
            <div style="color:#64746a;font-size:.9rem;margin-top:8px;line-height:1.55;">
                {detail.get("gejala", "Informasi gejala belum tersedia.")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# TAMPILAN BARU - SIDEBAR & BERANDA
# =========================================================
NAV_ITEMS = [
    ("Beranda", ""),
    ("Riwayat Analisis", ""),
    ("Informasi Daun", ""),
    ("Evaluasi Model", ""),
    ("Pengaturan", ""),
]

st.markdown(
    """<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Poppins', 'DM Sans', sans-serif; }
.stApp { background: linear-gradient(120deg, #f4fbf1 0%, #ffffff 45%, #e9f6e4 100%); }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 100% !important; padding: 1rem 1.5rem 3rem 1.5rem !important; }
section[data-testid="stSidebar"][aria-expanded="true"] { min-width: 270px !important; max-width: 270px !important; width: 270px !important; }
[data-testid="stSidebar"] { background: #ffffff; border-right: none; box-shadow: 4px 0 24px rgba(40,110,60,.06); }

.cl-brand { text-align: center; padding: 6px 0 18px; border-bottom: 1px solid #e6efe4; margin-bottom: 18px; }
.cl-brand-name { color: #0b4a2a; font-size: 1.45rem; font-weight: 700; line-height: 1.15; margin-top: 8px; }

[data-testid="stSidebar"] div.stButton > button {
    background: transparent; border: none; box-shadow: none; color: #2b3a30; font-weight: 500;
    border-radius: 18px; padding: .8rem 1rem; transform: none;
}
[data-testid="stSidebar"] div.stButton > button > div { justify-content: flex-start; width: 100%; }
[data-testid="stSidebar"] div.stButton > button:hover { background: #eef8ea; color: #0b4a2a; transform: none; }
[data-testid="stSidebar"] div.stButton > button[kind="primary"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] { background: #e3f3dc; color: #0b4a2a; font-weight: 700; }

.cl-side-deco { text-align: center; font-size: 4.5rem; opacity: .22; margin: 18px 0 0; }
.cl-side-box { display: flex; gap: 12px; align-items: center; background: linear-gradient(135deg, #effbea, #dff3d9);
    border-radius: 18px; padding: 16px; color: #0b4a2a; font-weight: 600; font-size: .9rem; line-height: 1.4; margin-top: 6px; }
.cl-side-foot { text-align: center; color: #5c6b60; font-size: .75rem; line-height: 1.6; margin-top: 22px; }

.cl-top { display: flex; align-items: center; justify-content: space-between; background: rgba(214,238,206,.65);
    border-radius: 26px; padding: 14px 26px; margin-bottom: 22px; }
.cl-top-l { display: flex; align-items: center; gap: 14px; }
.cl-top-title { font-size: 1.3rem; font-weight: 700; color: #123e27; line-height: 1.2; }
.cl-top-sub { font-size: .85rem; color: #35513f; }
.cl-top-r { display: flex; align-items: center; gap: 22px; }
.cl-avatar { width: 54px; height: 54px; border-radius: 50%; background: #0b4a2a; display: flex; align-items: center; justify-content: center; }

.cl-welcome { display: inline-flex; align-items: center; gap: 10px; background: #d9f0d1; color: #123e27; font-weight: 600;
    font-size: 1.1rem; padding: 8px 22px 8px 12px; border-radius: 100px; margin-bottom: 14px; }
.cl-title { color: #0b4a2a; font-weight: 800; font-size: clamp(2.8rem, 5vw, 5rem); line-height: 1.02; letter-spacing: -2px; margin-bottom: 18px; }
.cl-title span { color: #3aa535; }
.cl-lead { color: #17251d; font-size: 1.12rem; line-height: 1.6; max-width: 600px; margin-bottom: 22px; }
.cl-feats { display: flex; margin: 8px 0 26px; max-width: 640px; }
.cl-feat { flex: 1; text-align: center; padding: 0 10px; border-right: 1px solid #cfe5c9; font-size: .88rem; color: #17251d; line-height: 1.3; }
.cl-feat:last-child { border-right: none; }
.cl-feat-ic { width: 58px; height: 58px; border-radius: 16px; background: #dff1d8; margin: 0 auto 8px; display: flex; align-items: center; justify-content: center; }

div[data-testid="stElementContainer"]:has(.cl-cta-anchor) + div button,
.element-container:has(.cl-cta-anchor) + div button {
    background: #0b4a2a; border: none; border-radius: 100px; min-width: 330px; padding: 1rem 2.4rem;
    font-size: 1.35rem; font-weight: 700; color: #fff;
    box-shadow: 0 0 0 6px rgba(255,255,255,.9), 0 12px 26px rgba(11,74,42,.25);
}
div[data-testid="stElementContainer"]:has(.cl-cta-anchor) + div button:hover,
.element-container:has(.cl-cta-anchor) + div button:hover { background: #0e5c34; }

.cl-photo { position: relative; min-height: 640px; border-radius: 260px 28px 28px 150px; background-size: cover; background-position: center top;
    box-shadow: -14px 0 0 rgba(160,214,140,.28); margin-right: -1.5rem; overflow: hidden; }
.cl-photo-fallback { background: radial-gradient(circle at 55% 30%, #8fd36b 0, #3f9a4a 45%, #1c6b3a 100%); }
.cl-photo-leaf { position: absolute; top: 6%; left: 14%; opacity: .92; filter: drop-shadow(0 14px 18px rgba(0,40,10,.35)); }
.cl-photo-card { position: absolute; right: 24px; bottom: 30px; width: min(390px, 88%); background: rgba(255,255,255,.94);
    border-radius: 24px; padding: 20px 22px; box-shadow: 0 12px 30px rgba(0,0,0,.12); }
.cl-photo-card h4 { margin: 0 0 8px; color: #123e27; font-size: 1.2rem; display: flex; align-items: center; gap: 10px; }
.cl-photo-card p { margin: 0 0 12px; font-size: .95rem; line-height: 1.5; color: #263a2d; }
.cl-common { font-weight: 700; margin-bottom: 10px; color: #17251d; }
.cl-thumbs { display: flex; gap: 10px; }
.cl-thumb { flex: 1; text-align: center; font-size: .82rem; color: #17251d; }
.cl-thumb i { display: block; height: 64px; border-radius: 12px; background-size: cover; background-position: center; margin-bottom: 6px; }

.cl-wave { position: fixed; left: 270px; right: 0; bottom: 0; height: 80px; pointer-events: none; z-index: 0; }
.cl-wave svg { width: 100%; height: 100%; display: block; }
</style>""",
    unsafe_allow_html=True,
)



st.markdown(
    """<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito+Sans:opsz,wght@6..12,400;6..12,500;6..12,600;6..12,700;6..12,800;6..12,900&display=swap');
.stApp *:not([data-testid="stIconMaterial"]):not([class*="material"]):not(code):not(pre) {
    font-family: 'Nunito Sans', sans-serif !important;
}
:root { --green-dark:#064b1f; --green:#1c7c25; --green-mid:#5fae3b; --green-light:#dcefcf; }
.stApp { background: linear-gradient(115deg, #eef8e6 0%, #fbfef9 42%, #dcefcf 100%); }
[data-testid="stAppDeployButton"] { display: none; }
[data-testid="stHeader"] { height: 0; }
.block-container { padding: 1.1rem 1.25rem 7rem !important; }

/* sidebar */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #ffffff 55%, #eef8e6 100%); }
.cl-brand { padding-top: 0; }
.cl-brand-name { color: #064b1f; font-weight: 800; }
[data-testid="stSidebar"] div.stButton > button { justify-content: flex-start; border-radius: 16px; min-height: 54px; color: #243529; background: transparent; border: none; }
[data-testid="stSidebar"] div.stButton > button > div, [data-testid="stSidebar"] div.stButton > button > span { justify-content: flex-start; gap: 16px; }
[data-testid="stSidebar"] div.stButton > button p { font-size: 1rem; font-weight: 600; }
[data-testid="stSidebar"] div.stButton > button [data-testid="stIconMaterial"] { font-size: 27px; }
[data-testid="stSidebar"] div.stButton > button[kind="primary"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] { background: #dcefcf; color: #064b1f; }
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p { font-weight: 800; }
.cl-side-deco { opacity: 1; font-size: 0; margin: 25px 0 -10px; }
.cl-side-deco svg { width: 100%; display: block; }
.cl-side-box { background: linear-gradient(160deg, #e9f6df, #d5ecc5); color: #1c6b1d; font-weight: 700; }
.cl-side-foot { color: #35443a; }

/* keterangan (caption) lebih besar & lebih gelap, judul bagian lebih lega */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, .stMain small {
    font-size: 1rem !important; line-height: 1.55 !important; color: #3d5244 !important; opacity: 1 !important;
}
.stMain h3, .stMain h4 { margin-top: .6rem !important; padding-bottom: .35rem !important; }
.stMain h4 { font-size: 1.3rem !important; }
.stMain h3 { font-size: 1.5rem !important; }
@media (max-width: 800px) {
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { font-size: .92rem !important; }
}

/* tombol umum lebih hijau */
.stMain div.stButton > button { background: #0b5a22; border-color: #0b5a22; color: #fff; }

/* tombol kembali (semua halaman selain Beranda) */
.stMain .st-key-back div.stButton > button {
    background: #cfe8bf !important; color: #064b1f !important; border: 1.5px solid rgba(6,75,31,.14) !important;
    border-radius: 100px !important; padding: .4rem 1.3rem !important; font-weight: 700 !important;
    box-shadow: none !important;
}
.stMain .st-key-back div.stButton > button:hover { background: #c2e0ae !important; border-color: rgba(6,75,31,.28) !important; color: #064b1f !important; }
.stMain .st-key-back div.stButton > button:active { background: #b3d99b !important; }

/* popup konfirmasi */
div[data-testid="stDialog"] div[role="dialog"] { border-radius: 22px; }
div[data-testid="stDialog"] button[kind="secondary"] {
    background: #fff; color: #064b1f; border: 1.5px solid #b9dba6;
}
div[data-testid="stDialog"] button[kind="primary"] { background: #c0392b; border-color: #c0392b; color: #fff; }
div[data-testid="stDialog"] button[kind="primary"]:hover { background: #a93226; border-color: #a93226; }

/* header atas */
.cl-top { position: relative; z-index: 5; background: rgba(215,235,200,.80); backdrop-filter: blur(6px); border-radius: 24px; padding: 14px 24px; }
.cl-top-title { color: #064b1f; font-weight: 800; font-size: 1.45rem; }
.cl-top-sub { color: #263a2d; font-size: .92rem; }
.cl-avatar { background: #064b1f; }

/* hero kiri */
.cl-welcome { background: #cfe8bf; color: #0b3d18; font-weight: 700; font-size: 1.2rem; padding: 9px 24px 9px 16px; margin: 14px 0 10px 1.6rem; }
.cl-title, .cl-lead, .cl-feats { margin-left: 1.6rem; }
.cl-title { color: #064b1f; font-weight: 900; font-size: clamp(2.8rem, 5vw, 5.2rem); line-height: 1; letter-spacing: -1.5px; }
.cl-title span { color: #5cb51c; }
.cl-lead { color: #0f1f14; font-size: 1.22rem; line-height: 1.38; max-width: 550px; font-weight: 500; }
.cl-feat { border-right-color: #c5dfb7; font-weight: 600; }
.cl-feat-ic { background: #d8ecca; width: 62px; height: 56px; }
.cl-feat-ic svg { stroke: #1c6b1d; }

/* CTA */
.st-key-cta { position: relative; width: fit-content !important; margin: 0 0 0 1.6rem; }
.st-key-cta button, .stMain .st-key-cta div.stButton > button {
    background: #064b1f !important; border: none !important; border-radius: 100px !important;
    min-width: 340px; min-height: 76px; color: #fff !important;
    box-shadow: 0 0 0 8px #fff, 0 12px 28px rgba(6,75,31,.25) !important;
}
.st-key-cta button p { font-size: 1.45rem !important; font-weight: 800 !important; }
.st-key-cta button [data-testid="stIconMaterial"] { font-size: 42px !important; }
.st-key-cta::after { content: ""; position: absolute; right: -50px; top: -28px; width: 42px; height: 46px; pointer-events: none;
    background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 42 46' fill='none' stroke='%23f2b51d' stroke-width='5' stroke-linecap='round'%3E%3Cpath d='M5 16L16 3M15 27L34 17M17 39L38 42'/%3E%3C/svg%3E") center/contain no-repeat; }

/* foto kanan: naik ke belakang header, lengkung di kiri */
.cl-photo { z-index: 1; margin: -112px -1.25rem 0 -1rem; min-height: 800px; background-position: center;
    border-radius: 46% 0 0 42% / 42% 0 0 48%;
    box-shadow: -28px 0 0 rgba(185,222,158,.42), inset 0 -90px 90px -55px rgba(190,226,166,.75); }
.cl-photo-card { right: 30px; bottom: 105px; width: min(380px, 88%); border-radius: 22px; background: rgba(255,255,255,.96); }
.cl-photo-card h4 { color: #064b1f !important; font-weight: 800 !important; }
.cl-thumb { font-weight: 700; }

.cl-wave { height: 110px; z-index: 2; }

@media (max-width: 800px) {
    .cl-photo { margin: 20px 0 0; min-height: 520px; border-radius: 120px 24px 24px 90px; box-shadow: none; }
    .cl-title, .cl-lead, .cl-feats, .cl-welcome, .st-key-cta { margin-left: 0; }
    .st-key-cta button { min-width: 250px; }
    .cl-wave { left: 0; }
}
</style>""",
    unsafe_allow_html=True,
)


# Tombol bawaan Streamlit (» / garis tiga yang fixed) disembunyikan.
# Gantinya: garis tiga milik kita sendiri di dalam header (lihat render_topbar).
st.markdown(
    """<style>
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
    position: fixed !important;
    left: -9999px !important;
    top: 0 !important;
    opacity: 0 !important;
    pointer-events: none !important;
}
</style>""",
    unsafe_allow_html=True,
)


# ---------------- CSS KHUSUS HP (harus paling akhir supaya menang) ----------------
st.markdown(
    """<style>
@media (max-width: 800px), (pointer: coarse) and (max-width: 1200px) {
    /* sidebar: tidak lagi kekunci 270px, dan muat tanpa kepotong */
    section[data-testid="stSidebar"][aria-expanded="true"] {
        min-width: min(82vw, 300px) !important;
        max-width: min(82vw, 300px) !important;
        width: min(82vw, 300px) !important;
    }
    /* sidebar HP dibuat sama persis dengan laptop (logo, menu, hiasan daun, kotak AI) */
    [data-testid="stSidebar"] > div:first-child { padding-top: .5rem; }

    /* konten */
    .block-container { padding: .6rem .8rem 5rem !important; }
    h1 { font-size: 1.7rem !important; }

    /* header atas */
    .cl-top { padding: 10px 14px; border-radius: 18px; margin-bottom: 14px; }
    .cl-top-sub { font-size: .7rem; }
    .cl-top-r { gap: 10px; }
    .cl-top-r svg { width: 22px; height: 22px; }
    .cl-avatar { width: 38px; height: 38px; }
    .cl-avatar svg { width: 20px; height: 20px; }
    .cl-top-title { font-size: 1.1rem; }

    /* hero */
    .cl-welcome { font-size: .95rem; padding: 6px 16px 6px 10px; margin: 6px 0 8px 0; }
    .cl-title { font-size: 2.6rem; letter-spacing: -1px; }
    .cl-title svg { width: 40px; height: 32px; }
    .cl-lead { font-size: 1rem; line-height: 1.5; }
    .cl-feats { flex-wrap: nowrap; margin: 4px 0 20px; max-width: 100%; }
    .cl-feat { flex: 1 1 0; min-width: 0; border-right: 1px solid #c5dfb7; padding: 0 2px; font-size: .64rem; }
    .cl-feat-ic { width: 42px; height: 40px; border-radius: 12px; }
    .cl-feat-ic svg { width: 22px; height: 22px; }

    /* tombol CTA */
    .st-key-cta { width: 100% !important; margin: 0 0 8px 0; }
    .st-key-cta button, .stMain .st-key-cta div.stButton > button {
        min-width: 0 !important; width: 100% !important; min-height: 58px;
        box-shadow: 0 0 0 4px #fff, 0 8px 18px rgba(6,75,31,.25) !important;
    }
    .st-key-cta button p { font-size: 1.1rem !important; }
    .st-key-cta button [data-testid="stIconMaterial"] { font-size: 30px !important; }
    .st-key-cta::after { display: none; }

    /* foto + kartu */
    .cl-photo { min-height: 460px; height: auto !important; margin: 12px 0 0 !important;
        border-radius: 90px 22px 22px 60px; }
    .cl-photo-card { left: 10px; right: 10px; bottom: 12px !important; width: auto; padding: 14px; }
    .cl-photo-card h4 { font-size: 1.05rem; }
    .cl-photo-card p { font-size: .85rem; margin-bottom: 8px; }
    .cl-thumb i { height: 52px; }

    /* ombak bawah dikecilkan biar nggak nutup konten */
    .cl-wave { position: relative !important; left: auto; right: auto; bottom: auto; height: 60px; margin: 14px -.8rem -5rem; }

    /* kartu & hasil */
    .result-card { padding: 18px; }
    .result-confidence { font-size: 2.1rem; }
    div[data-testid="stMetric"] { padding: 8px 10px; }
}
</style>""",
    unsafe_allow_html=True,
)


# ---------------- HEADER BAR (ikut scroll) + HAMBURGER DI DALAMNYA ----------------
st.markdown(
    """<style>
/* hilangkan titik tiga (menu Streamlit) */
[data-testid="stMainMenu"], #MainMenu, [data-testid="stToolbarActions"] { display: none !important; }

/* padding atas konten dibuat sama di semua halaman */
.stMain .block-container, [data-testid="stMainBlockContainer"] { padding-top: .6rem !important; }

/* blok <style> / iframe kosong tidak makan jarak */
[data-testid="stElementContainer"]:has(iframe[height="0"]) { position:absolute; height:0; overflow:hidden; }
[data-testid="stElementContainer"]:has(style):not(:has(.cl-wave)),
.element-container:has(style):not(:has(.cl-wave)) {
    position:absolute !important; height:0 !important; margin:0 !important; overflow:hidden !important;
}

/* header bar TIDAK nempel: ikut ter-scroll dan hilang ke atas bareng konten */
[data-testid="stElementContainer"]:has(.cl-top), .element-container:has(.cl-top) {
    position: relative !important; top: auto !important;
}
/* tanpa efek blur (berat di HP) */
.cl-top { min-height: 76px; box-sizing: border-box; background: rgba(224,241,212,.96);
    -webkit-backdrop-filter: none !important; backdrop-filter: none !important; }

/* animasi buka/tutup sidebar dipercepat */
section[data-testid="stSidebar"] { transition-duration: .16s !important; }

/* header/toolbar bawaan Streamlit TIDAK boleh menutupi garis tiga (klik harus tembus) */
[data-testid="stHeader"], [data-testid="stHeader"] *,
[data-testid="stToolbar"], [data-testid="stToolbar"] *,
[data-testid="stDecoration"], [data-testid="stStatusWidget"] { pointer-events: none !important; }

/* garis tiga milik kita: kotak hijau senada dengan header, selalu kelihatan (HP tidak punya hover) */
.cl-hamb {
    position: relative; z-index: 6; pointer-events: auto;
    width: 46px; height: 46px; min-width: 46px; border-radius: 14px; cursor: pointer;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
    background: #cfe8bf; border: 1.5px solid rgba(6,75,31,.14);
    -webkit-tap-highlight-color: transparent; user-select: none; touch-action: manipulation;
}
.cl-hamb:hover { background: #c2e0ae; border-color: rgba(6,75,31,.28); }
.cl-hamb:active { background: #b3d99b; transform: scale(.96); }
.cl-hamb svg { pointer-events: none; display: block; }

@media (min-width: 801px) {
    .stApp { --u: min(1vw, 1.72vh); }
    .cl-top { min-height: clamp(72px, calc(var(--u) * 5.9), 118px) !important; border-radius: clamp(22px, calc(var(--u) * 1.9), 36px) !important; }
    .cl-top-title { font-size: clamp(1.3rem, calc(var(--u) * 1.7), 2.1rem) !important; }
    .cl-top-sub { font-size: clamp(.85rem, calc(var(--u) * 1), 1.25rem) !important; }
    .cl-hamb { width: clamp(46px, calc(var(--u) * 3.1), 64px); height: clamp(46px, calc(var(--u) * 3.1), 64px); }
}

@media (max-width: 800px) {
    .cl-top { min-height: 62px; }
    .cl-top-l { gap: 8px; }
    .cl-hamb { width: 44px; height: 44px; min-width: 44px; }
    .cl-top-title { font-size: 1.05rem; }
}
</style>""",
    unsafe_allow_html=True,
)


I_HAMB = '<path d="M4 6h16M4 12h16M4 18h16"/>'

# Script ini dipasang LANGSUNG di halaman utama (bukan di dalam iframe),
# jadi tetap hidup walau halaman di-rerun berkali-kali.
#
# [PERBAIKAN v2] Cara kerja:
#  - tiap tap: baca status sidebar SAAT ITU, tunggu tombol bawaan Streamlit muncul (maks 2,5 detik),
#    lalu klik SEKALI. Tidak ada klik berulang, jadi tidak mungkin bolak-balik sendiri.
#  - kalau kamu menekan tombol bawaan (<< / >>) sendiri, semua otomatisasi yang masih tertunda dibatalkan.
#  - anti dobel-tap 250 ms.
HAMB_JS = r"""
(function () {
    var w = window;
    var CLOSE_SEL = [
        '[data-testid="stSidebarCollapseButton"] button',
        '[data-testid="stSidebarCollapseButton"]',
        '[data-testid="stSidebarHeader"] button',
        'button[aria-label="Close sidebar"]',
        'button[aria-label*="ollapse sidebar"]',
        'button[aria-label*="lose sidebar"]'
    ];
    var OPEN_SEL = [
        '[data-testid="stExpandSidebarButton"]',
        '[data-testid="stSidebarCollapsedControl"] button',
        '[data-testid="collapsedControl"] button',
        'button[aria-label*="pen sidebar"]',
        'button[aria-label*="xpand sidebar"]'
    ];
    var NATIVE = '[data-testid="stSidebarCollapseButton"], [data-testid="stExpandSidebarButton"], ' +
        '[data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"], [data-testid="stSidebarHeader"]';

    function isOpen() {
        var s = document.querySelector('section[data-testid="stSidebar"]');
        return !!s && s.getAttribute('aria-expanded') === 'true';
    }
    function findBtn(sels) {
        for (var i = 0; i < sels.length; i++) {
            var b = document.querySelector(sels[i]);
            if (b) {
                if (b.tagName !== 'BUTTON') { b = b.querySelector('button') || b; }
                return b;
            }
        }
        return null;
    }
    function cancelAuto() {
        if (w.__clWait) { clearTimeout(w.__clWait); w.__clWait = null; }
        if (w.__clCloseT) { clearTimeout(w.__clCloseT); w.__clCloseT = null; }
    }

    // klik SEKALI saja
    function setSidebar(want) {
        cancelAuto();
        if (isOpen() === want) return;
        var t0 = Date.now();
        (function look() {
            if (isOpen() === want) return;
            var b = findBtn(want ? OPEN_SEL : CLOSE_SEL);
            if (b) { try { b.click(); } catch (e) {} return; }
            if (Date.now() - t0 < 2500) { w.__clWait = setTimeout(look, 60); }
        })();
    }
    function tap() {
        var now = Date.now();
        if (now - (w.__clLast || 0) < 250) return;
        w.__clLast = now;
        setSidebar(!isOpen());
    }

    // dipanggil dari Python setelah pindah halaman: tutup sidebar di layar sempit
    w.__clCloseMobile = function () {
        if (w.innerWidth > 800 && !w.matchMedia('(pointer: coarse)').matches) return;
        if (w.__clCloseT) { clearTimeout(w.__clCloseT); }
        w.__clCloseT = setTimeout(function () {
            w.__clCloseT = null;
            if (Date.now() - (w.__clUserAt || 0) < 1500) return;
            if (isOpen()) setSidebar(false);
        }, 150);
    };

    // apakah titik klik berada di dalam kotak garis tiga (walau ada elemen lain yang menutupi)?
    function inHamb(e) {
        var h = document.querySelector('.cl-hamb');
        if (!h || e.clientX == null) return false;
        var r = h.getBoundingClientRect();
        if (!r.width) return false;
        return e.clientX >= r.left - 2 && e.clientX <= r.right + 2 &&
               e.clientY >= r.top - 2 && e.clientY <= r.bottom + 2;
    }
    function onClick(e) {
        var t = e.target;
        if (!t || !t.closest) return;
        // pengguna menekan tombol bawaan (<< / >>) sendiri -> batalkan otomatisasi
        if (e.isTrusted && t.closest(NATIVE)) { cancelAuto(); w.__clUserAt = Date.now(); return; }
        var onIt = !!t.closest('.cl-hamb');
        if (!onIt && !t.closest('section[data-testid="stSidebar"], [role="dialog"]') && inHamb(e)) { onIt = true; }
        if (!onIt) return;
        e.preventDefault();
        e.stopPropagation();
        tap();
    }
    function onKey(e) {
        if (e.key !== 'Enter' && e.key !== ' ') return;
        var t = e.target;
        if (t && t.closest && t.closest('.cl-hamb')) { e.preventDefault(); tap(); }
    }

    if (w.__clListener) { document.removeEventListener('click', w.__clListener, true); }
    if (w.__clKeyListener) { document.removeEventListener('keydown', w.__clKeyListener, true); }
    w.__clListener = onClick;
    w.__clKeyListener = onKey;
    document.addEventListener('click', w.__clListener, true);
    document.addEventListener('keydown', w.__clKeyListener, true);
})();
"""


def render_topbar(close_sidebar=False):
    st.markdown(
        '<div class="cl-top"><div class="cl-top-l">'
        '<div class="cl-hamb" role="button" aria-label="Menu" tabindex="0">'
        '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#064b1f" stroke-width="2.4" '
        'stroke-linecap="round">' + I_HAMB + '</svg></div>'
        + logo(48) +
        '<div><div class="cl-top-title">Cassava Leaf Doctor</div>'
        '<div class="cl-top-sub">Deteksi penyakit daun singkong berbasis AI</div></div></div></div>',
        unsafe_allow_html=True,
    )
    # SATU iframe yang selalu ada (jumlah elemen tetap): memasang script ke halaman utama,
    # lalu menutup sidebar di HP bila baru pindah halaman.
    components.html(
        "<script>"
        "const w = window.parent, d = w.document;"
        "const s = d.createElement('script');"
        "s.textContent = " + json.dumps(HAMB_JS) + ";"
        "d.head.appendChild(s); s.remove();"
        + ("if (w.__clCloseMobile) w.__clCloseMobile();" if close_sidebar else "")
        + "</script>",
        height=0,
    )


def _shade(hexcol, f):
    """Gelapkan (f<1) atau terangkan (f>1) warna hex."""
    h = hexcol.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    if f > 1:
        r, g, b = (min(255, int(c + (255 - c) * (f - 1))) for c in (r, g, b))
    else:
        r, g, b = (int(c * f) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def _build_leaves():
    """Daun hijau kecil bergaya 3D yang jatuh sambil berputar di Beranda (murni CSS)."""
    cols = ["#5fae3b", "#3aa535", "#8fd36b", "#2f8b36", "#6dbb4a"]
    conf = [  # kiri(%), ukuran(px), durasi(s), jeda(s), geser-x(px), putar-z, putar-x, putar-y, warna
        (6, 26, 17, -2, 60, 200, 300, 420, 0), (15, 20, 21, -9, -50, -240, -360, 300, 2),
        (27, 30, 19, -5, 70, 260, 420, -360, 1), (38, 22, 23, -14, -60, -200, 300, -420, 3),
        (49, 28, 18, -7, 55, 220, -300, 360, 4), (58, 20, 22, -17, -45, -260, 360, 300, 0),
        (68, 24, 20, -11, 50, 240, -420, -300, 2), (80, 22, 24, -3, -55, -220, 300, 420, 1),
    ]
    out = ['<div class="cl-leaves" aria-hidden="true">']
    for left, size, dur, delay, dx, rz, rx, ry, c in conf:
        base = cols[c]
        dark, light = _shade(base, .72), _shade(base, 1.28)
        svg = (
            "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'>"
            "<defs><linearGradient id='g' x1='0' y1='0' x2='0' y2='1'>"
            "<stop offset='0' stop-color='white' stop-opacity='.35'/><stop offset='1' stop-color='black' stop-opacity='.18'/>"
            "</linearGradient></defs>"
            "<path d='M12 1C5 6 3 13 12 23Z' fill='" + dark + "'/>"
            "<path d='M12 1C19 6 21 13 12 23Z' fill='" + light + "'/>"
            "<path d='M12 1C5 6 3 13 12 23C21 13 19 6 12 1Z' fill='url(%23g)'/>"
            "<path d='M12 3V21' stroke='white' stroke-opacity='.6' stroke-width='.9' fill='none'/>"
            "<path d='M12 9L8 6.5M12 13L7.5 10.5M12 9L16 6.5M12 13L16.5 10.5' stroke='white' stroke-opacity='.3' stroke-width='.6' fill='none'/>"
            "</svg>"
        )
        out.append(
            f'<i style="left:{left}%;width:calc(var(--lf) * {size}px);height:calc(var(--lf) * {size}px);'
            f'animation-duration:{dur}s;animation-delay:{delay}s;--dx:{dx}px;--rz:{rz}deg;--rx:{rx}deg;--ry:{ry}deg;'
            f'background-image:url(data:image/svg+xml;utf8,{quote(svg, safe="")});"></i>'
        )
    out.append("</div>")
    out.append(
        "<style>"
        ".cl-leaves{--lf:1;position:fixed;inset:0;pointer-events:none;overflow:hidden;z-index:5;perspective:700px;}"
        "@media (min-width:801px){.cl-leaves{--lf:2}}"
        ".cl-leaves i{position:absolute;top:-6vh;background-size:contain;background-repeat:no-repeat;"
        "opacity:0;animation-name:clfall;animation-timing-function:linear;animation-iteration-count:infinite;"
        "will-change:transform;transform-style:preserve-3d;filter:drop-shadow(2px 5px 4px rgba(10,60,20,.28));}"
        "@keyframes clfall{"
        "0%{transform:translate3d(0,0,0) rotateZ(0) rotateX(0) rotateY(0);opacity:0}"
        "8%{opacity:.85}"
        "25%{transform:translate3d(var(--dx),28vh,0) rotateZ(calc(var(--rz)*.3)) rotateX(calc(var(--rx)*.25)) rotateY(calc(var(--ry)*.25))}"
        "50%{transform:translate3d(calc(var(--dx)*-.4),58vh,0) rotateZ(calc(var(--rz)*.6)) rotateX(calc(var(--rx)*.5)) rotateY(calc(var(--ry)*.5))}"
        "75%{transform:translate3d(calc(var(--dx)*.7),86vh,0) rotateZ(calc(var(--rz)*.85)) rotateX(calc(var(--rx)*.75)) rotateY(calc(var(--ry)*.75))}"
        "92%{opacity:.8}"
        "100%{transform:translate3d(calc(var(--dx)*-.2),112vh,0) rotateZ(var(--rz)) rotateX(var(--rx)) rotateY(var(--ry));opacity:0}}"
        "@media (max-width:800px){.cl-leaves i:nth-child(n+5){display:none}}"
        "@media (prefers-reduced-motion:reduce){.cl-leaves{display:none}}"
        "</style>"
    )
    return "".join(out)


LEAVES_HTML = _build_leaves()



@st.cache_data(show_spinner=False)
def img_uri(path):
    if not path or not os.path.isfile(path):
        return None
    ext = os.path.splitext(path)[1].lower().strip(".")
    mime = {"png": "png", "webp": "webp"}.get(ext, "jpeg")
    with open(path, "rb") as f:
        return f"data:image/{mime};base64," + base64.b64encode(f.read()).decode()


def asset_folders():
    here = os.path.dirname(os.path.abspath(__file__))
    out = []
    for f in (here, os.path.join(here, "assets"), ASSETS, os.path.join(BASE, "assets"), os.getcwd()):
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
                # toleran: "cassava_leaf (1).jpg", "cassava_leaf.jpg.jpg", huruf besar, dll.
                if low.startswith(stem.lower()) and any(e in low for e in exts):
                    p = os.path.join(folder, name)
                    if os.path.isfile(p):
                        return p
    return None


def icon(inner, size=28, color="#2e8b3e"):
    return (
        '<svg width="%d" height="%d" viewBox="0 0 24 24" fill="none" stroke="%s" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round">%s</svg>' % (size, size, color, inner)
    )


def cassava_leaf_svg(size, with_cross=True):
    """Daun singkong asli: menjari, 7 lobus lanset menyebar dari satu titik + tangkai panjang."""
    lobes = ""
    for ang, ln, wd in [(-78, 34, 6.2), (-52, 40, 7), (-26, 44, 7.6), (0, 47, 8), (26, 44, 7.6), (52, 40, 7), (78, 34, 6.2)]:
        shade = "#2f9e44" if ang % 52 else "#238636"
        lobes += (
            '<g transform="rotate(%d 50 56)">'
            '<path d="M50 56C%.1f %.1f %.1f %.1f 50 %.1fC%.1f %.1f %.1f %.1f 50 56z" fill="%s"/>'
            '<path d="M50 54V%.1f" stroke="#b7e68a" stroke-width="1.3" stroke-linecap="round"/>'
            '</g>'
        ) % (
            ang,
            50 + wd, 56 - ln * 0.22, 50 + wd * 1.05, 56 - ln * 0.7, 56 - ln,
            50 - wd * 1.05, 56 - ln * 0.7, 50 - wd, 56 - ln * 0.22,
            shade, 56 - ln + 6,
        )
    cross = (
        '<circle cx="50" cy="56" r="9" fill="#fff"/>'
        '<path d="M50 50.5v11M44.5 56h11" stroke="#2f9e44" stroke-width="3.4" stroke-linecap="round"/>'
        if with_cross else '<circle cx="50" cy="56" r="3" fill="#7a4a24"/>'
    )
    return (
        '<svg width="%d" height="%d" viewBox="0 0 100 100">'
        '<path d="M50 56C50 72 49 84 47 96" stroke="#b5533c" stroke-width="3.2" fill="none" stroke-linecap="round"/>'
        + lobes + cross + '</svg>'
    ) % (size, size)


def logo(size):
    leaf = "M50 82C24 62 24 30 50 6C76 30 76 62 50 82z"
    return (
        '<svg width="%d" height="%d" viewBox="0 0 100 100">'
        '<g transform="rotate(-58 50 82) translate(9 15) scale(.82)"><path d="' + leaf + '" fill="#6cbf1f"/></g>'
        '<g transform="rotate(58 50 82) translate(9 15) scale(.82)"><path d="' + leaf + '" fill="#3f9b1c"/></g>'
        '<path d="' + leaf + '" fill="#13752b"/>'
        '<path d="M50 80V22" stroke="#8fd05a" stroke-width="2.5" stroke-linecap="round"/>'
        '<circle cx="50" cy="60" r="19" fill="#fff"/>'
        '<path d="M50 49v22M39 60h22" stroke="#13752b" stroke-width="7" stroke-linecap="round"/>'
        '</svg>'
    ) % (size, size)


LEAF = (
    '<path d="M20 3C10 3 4 8 4 15c0 1.6.4 3 1 4C15 21 21 15 20 3z" fill="#2f8f1f" stroke="#2f8f1f"/>'
    '<path d="M3 22C7 15 11 11 16 8" stroke="#2f8f1f"/>'
    '<path d="M7.5 16.5C10 13 12.5 10.5 16 8" stroke="#dff1d8" stroke-width="1.4"/>'
)
I_SEARCH = '<circle cx="11" cy="11" r="7"/><path d="M21 21l-5-5"/><path d="M8.5 11.5l2 2 3.5-4"/>'
I_SHIELD = '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M8.5 12l2.5 2.5L16 9.5"/>'
I_BOLT = '<path d="M13 2L4 14h7l-1 8 9-12h-7z"/>'
I_SPROUT = '<path d="M12 21v-9"/><path d="M12 12C12 8 9 6 5 6c0 4 2 6 7 6z"/><path d="M12 14c0-3 2-5 6-5 0 4-2 5-6 5z"/>'
I_SUN = '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>'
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


def page_title(text, inner):
    st.markdown(
        '<div class="cl-h1">' + icon(inner, 38, "#064b1f") + '<span>' + text + '</span></div>',
        unsafe_allow_html=True,
    )


def _mask(inner):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" '
           'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">' + inner + '</svg>')
    return 'url("data:image/svg+xml;utf8,' + urllib.parse.quote(svg) + '")'


_nav_icons = [I_HOME, I_HISTORY, I_BOOK, I_CHART, I_GEAR]
_css = (
    ".cl-h1{display:flex;align-items:center;gap:14px;color:#064b1f;font-weight:800;"
    "font-size:2.3rem;line-height:1.15;margin:.2rem 0 .6rem;}"
    "@media (max-width:800px){.cl-h1{font-size:1.5rem;gap:10px}.cl-h1 svg{width:28px;height:28px}}"
    '[data-testid="stSidebar"] div.stButton > button p::before,.st-key-cta button p::before{'
    'content:"";display:inline-block;background-color:currentColor;vertical-align:-6px;'
    '-webkit-mask-repeat:no-repeat;mask-repeat:no-repeat;-webkit-mask-position:center;mask-position:center;'
    '-webkit-mask-size:contain;mask-size:contain;}'
    '[data-testid="stSidebar"] div.stButton > button p::before{width:26px;height:26px;margin-right:16px;}'
)
for _i, _ic in enumerate(_nav_icons):
    _css += (".st-key-nav_%d button p::before{-webkit-mask-image:%s;mask-image:%s;}" % (_i, _mask(_ic), _mask(_ic)))
_css += (".st-key-cta button p::before{width:30px;height:30px;margin-right:12px;vertical-align:-5px;"
         "-webkit-mask-image:%s;mask-image:%s;}" % (_mask(I_PLAY), _mask(I_PLAY)))
st.markdown("<style>" + _css + "</style>", unsafe_allow_html=True)


# Header + garis tiga dibuat PERTAMA (sebelum sidebar), supaya selalu muncul duluan.
render_topbar(st.session_state.pop("close_sidebar", False))


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown(
        '<div class="cl-brand">' + logo(96) + '<div class="cl-brand-name">Cassava Leaf<br>Doctor</div></div>',
        unsafe_allow_html=True,
    )
    for page_key, _unused in NAV_ITEMS:
        st.button(
            page_key,
            key="nav_%d" % [k for k, _ in NAV_ITEMS].index(page_key),
            on_click=go_to,
            args=(page_key,),
            type="primary" if st.session_state.nav_choice == page_key else "secondary",
            use_container_width=True,
        )
    st.markdown(
        '<div class="cl-side-deco"><svg viewBox="0 0 200 150" fill="#8fcf72">'
        '<path d="M105 150C100 100 110 70 150 40" stroke="#8fcf72" stroke-width="2" fill="none" opacity=".35"/>'
        '<path d="M150 42C140 15 160 2 190 0C192 25 178 42 150 42z" opacity=".30"/>'
        '<path d="M125 72C95 70 82 50 80 28C110 30 126 46 125 72z" opacity=".25"/>'
        '<path d="M120 90C135 62 160 58 186 66C170 92 147 100 120 90z" opacity=".35"/>'
        '<path d="M0 118C60 85 130 130 200 108V150H0z" opacity=".22"/></svg></div>'
        '<div class="cl-side-box">' + icon(I_SPROUT, 34, "#2e8b3e") +
        '<span>Teknologi AI<br>untuk Pertanian<br>Lebih Sehat</span></div>'
        '<div class="cl-side-foot">© 2025 Cassava Leaf Doctor</div>',
        unsafe_allow_html=True,
    )

selected_page = st.session_state.nav_choice


# =========================================================
# HALAMAN 1 - BERANDA
# =========================================================
if selected_page == "Beranda":
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        feats = [
            (I_SEARCH, "Deteksi<br>Penyakit"),
            (I_SHIELD, "Akurasi<br>Tinggi"),
            (I_BOLT, "Cepat &amp;<br>Mudah"),
            (I_SPROUT, "Mendukung<br>Pertanian Sehat"),
        ]
        feats_html = "".join(
            '<div class="cl-feat"><div class="cl-feat-ic">' + icon(ic, 30) + '</div>' + txt + '</div>'
            for ic, txt in feats
        )
        strokes = (
            '<svg width="60" height="46" viewBox="0 0 60 46" fill="none" style="margin-left:10px;vertical-align:middle">'
            '<path d="M10 16l32-10M18 28l36-4M14 40l26 5" stroke="#3aa535" stroke-width="4" stroke-linecap="round"/></svg>'
        )
        st.markdown(
            '<div class="cl-welcome">' + icon(LEAF, 24) + 'Selamat Datang di</div>'
            '<div class="cl-title">Cassava Leaf<br><span>Doctor</span>' + strokes + '</div>'
            '<p class="cl-lead">Aplikasi ini membantu Anda mendeteksi <b>penyakit</b> pada daun singkong '
            'menggunakan teknologi kecerdasan buatan (AI), sehingga petani dapat mengambil '
            'tindakan lebih cepat dan tepat.</p>'
            '<div class="cl-feats">' + feats_html + '</div>'
            '<div class="cl-cta-anchor"></div>',
            unsafe_allow_html=True,
        )
        if st.button("Mulai Analisis  →", key="cta"):
            go_to("Mulai Analisis")
            st.rerun()

    with right:
        hero_uri = img_uri(find_asset("cassava_leaf", "daun_singkong", "hero", "leaf"))
        if not hero_uri:
            st.warning(
                "Foto cassava_leaf.jpg belum ditemukan. Taruh di folder: "
                + asset_folders()[0]
                + " | Isi folder itu: "
                + ", ".join(sorted(os.listdir(asset_folders()[0]))[:25])
            )
        if hero_uri:
            photo_open = '<div class="cl-photo" style="background-image:url(\'' + hero_uri + '\');">'
        else:
            photo_open = '<div class="cl-photo cl-photo-fallback"><div class="cl-photo-leaf">' + cassava_leaf_svg(330, False) + '</div>'

        fallback_bg = [
            "linear-gradient(135deg,#7fb069,#3f7d3a)",
            "linear-gradient(135deg,#d9a441,#7a8f3a)",
            "linear-gradient(135deg,#a8c66c,#5f8f3b)",
        ]
        diseases = [
            ("Bercak Daun", ("bercak_daun", "bercak")),
            ("Karat Daun", ("karat_daun", "karat")),
            ("Mosaik Daun", ("mosaik_daun", "mosaik")),
        ]
        thumbs = ""
        for n, (label, stems) in enumerate(diseases):
            uri = img_uri(find_asset(*stems))
            bg = "url('" + uri + "')" if uri else fallback_bg[n]
            thumbs += '<div class="cl-thumb"><i style="background-image:' + bg + ';"></i>' + label + '</div>'

        st.markdown(
            photo_open +
            '<div class="cl-photo-card"><h4>' + icon(LEAF, 26) + 'Daun Singkong</h4>'
            '<p>Daun singkong merupakan bagian penting dari tanaman singkong yang berfungsi '
            'dalam proses fotosintesis dan pertumbuhan tanaman.</p>'
            '<div class="cl-common" style="display:flex;align-items:center;gap:8px;">' + icon(I_WARN, 22, "#e9a600") + 'Penyakit Umum:</div>'
            '<div class="cl-thumbs">' + thumbs + '</div></div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="cl-wave"><svg viewBox="0 0 1440 120" preserveAspectRatio="none">'
        '<path d="M0 55C190 5 390 -5 650 40S1120 45 1440 0V120H0z" fill="#a9d98b" opacity=".75"/>'
        '<path d="M0 82C260 30 520 35 800 70S1220 65 1440 30V120H0z" fill="#5fae3b"/>'
        '<path d="M0 105C300 70 560 68 850 95S1260 90 1440 65V120H0z" fill="#2f8b36"/></svg></div>'
        + LEAVES_HTML +
        '<style>.footer{display:none}'
        # ombak hijau nyambung penuh saat sidebar ditutup
        '@media (min-width: 801px) {'
        '.cl-wave { left: 0 !important; }'
        '.stApp:has(section[data-testid="stSidebar"][aria-expanded="true"]) .cl-wave { left: 270px !important; }'
        '}'
        '@media (min-width: 801px) and (pointer: fine) {'
        'html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], .stMain {'
        'height:100vh !important; max-height:100vh !important; overflow:hidden !important; overscroll-behavior:none; }'
        '.block-container { padding-bottom:0 !important; }'
        '}'
        # FOTO di dalam garis (seperti referensi): atas = tepat di bawah header, kanan = sejajar ujung header
        '@media (min-width: 801px) {'
        '.stApp { --sbw: 0px; }'
        '.stApp:has(section[data-testid="stSidebar"][aria-expanded="true"]) { --sbw: 270px; }'
        '.cl-photo { position:fixed !important; right:1.25rem !important; bottom:0 !important; left:auto !important;'
        ' top:calc(.6rem + clamp(72px, calc(var(--u) * 5.9), 118px) + 8px) !important;'
        ' width:calc((100vw - var(--sbw)) * .44) !important; height:auto !important; min-height:0 !important; margin:0 !important;'
        ' z-index:auto !important; border-radius:48% 26px 0 46% / 40% 26px 0 50% !important;'
        ' box-shadow:-24px 0 0 rgba(185,222,158,.42) !important; background-position:42% center !important; }'
        '.cl-photo::after { content:""; position:absolute; inset:0; pointer-events:none;'
        ' background:'
        'linear-gradient(90deg, rgba(238,248,230,.62) 0%, rgba(238,248,230,0) 30%),'
        'linear-gradient(0deg, rgba(190,226,166,.9) 0%, rgba(190,226,166,0) 28%),'
        'rgba(255,255,255,.10); }'
        '.cl-photo-card { z-index:10 !important; right:30px !important; bottom:118px !important;'
        ' width:53% !important; padding:calc(var(--u) * 1.3) calc(var(--u) * 1.5) !important; }'
        '.cl-photo-card h4 { font-size:clamp(1.1rem, calc(var(--u) * 1.25), 1.7rem) !important; }'
        '.cl-photo-card p { font-size:clamp(.88rem, calc(var(--u) * 1.05), 1.3rem) !important; line-height:1.5 !important; margin:0 0 calc(var(--u) * .7) !important; }'
        '.cl-common { font-size:clamp(.95rem, calc(var(--u) * 1.1), 1.4rem) !important; }'
        '.cl-thumb { font-size:clamp(.76rem, calc(var(--u) * .92), 1.15rem) !important; }'
        '.cl-thumb i { height:calc(var(--u) * 4.1) !important; min-height:52px; }'
        '.stApp { --u: min(1vw, 1.72vh); --lx: clamp(1rem, calc(var(--u) * 1.9), 3rem); }'
        '.cl-welcome { font-size:clamp(1rem, calc(var(--u) * 1.4), 1.8rem) !important; margin-left:var(--lx) !important; }'
        '.cl-title { font-size:clamp(2.4rem, calc(var(--u) * 4.9), 7.5rem) !important; margin-left:var(--lx) !important; }'
        '.cl-lead { font-size:clamp(.98rem, calc(var(--u) * 1.38), 1.9rem) !important; line-height:1.42 !important; font-weight:500 !important;'
        ' color:#0f1f14 !important; max-width:calc(var(--u) * 31) !important; margin:0 0 calc(var(--u) * 1.4) var(--lx) !important; }'
        '.cl-feats { margin-left:var(--lx) !important; max-width:calc(var(--u) * 33) !important; }'
        '.cl-feat { font-size:clamp(.8rem, calc(var(--u) * 1.04), 1.3rem) !important; }'
        '.cl-feat-ic { width:calc(var(--u) * 3.7) !important; height:calc(var(--u) * 3.5) !important; min-width:48px; min-height:46px; }'
        '.cl-feat-ic svg { width:55% !important; height:55% !important; }'
        '.st-key-cta { margin-left:var(--lx) !important; }'
        '.st-key-cta button { min-width:calc(var(--u) * 21) !important; min-height:calc(var(--u) * 4.6) !important; }'
        '.st-key-cta button p { font-size:clamp(1.2rem, calc(var(--u) * 1.65), 2.1rem) !important; }'
        '.cl-top { background:radial-gradient(ellipse 34% 320% at 100% 50%, rgba(244,251,238,.60) 0 96%, rgba(244,251,238,0) 100%), rgba(224,241,212,.96) !important; }'
        '}'
        '</style>',
        unsafe_allow_html=True,
    )


# =========================================================
# HALAMAN 2 - MULAI ANALISIS
# =========================================================
elif selected_page == "Mulai Analisis":
    back_button("Beranda", "Kembali ke Beranda")
    page_title("Mulai Analisis", I_CAMERA)
    st.caption("Pilih foto daun singkong dari perangkat atau ambil gambar menggunakan kamera.")

   # ---- tombol sumber foto: "Pilih Foto" dan "Ambil Foto (Kamera)" bersebelahan ----
    I_IMAGE = ('<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9.5" r="1.5"/>'
               '<path d="M21 16l-5-5L5 20"/>')

    st.markdown(
        """<style>
[data-testid="stFileUploaderDropzone"] { border: none !important; background: transparent !important;
    padding: 0 !important; min-height: 0 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] { display: none !important; }
[data-testid="stFileUploaderDropzone"] > span { width: 100%; display: block; margin: 0; }
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"],
.stMain .st-key-btn_camera div.stButton > button {
    width: 100%; min-height: 46px; border-radius: 12px; border: none; background: #1c7c25; color: #fff;
}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:hover,
.stMain .st-key-btn_camera div.stButton > button:hover { background: #16651e; color: #fff; }
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] > * { display: none !important; }
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]::after {
    content: "Pilih Foto"; font-size: 1rem; font-weight: 700; color: #fff;
}
[class*="st-key-cam_"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]::after {
    content: "Buka Kamera";
}
[class*="st-key-cam_"] [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]::before {
    -webkit-mask-image: ICON_CAM; mask-image: ICON_CAM;
}
.st-key-btn_camera button p { font-size: 1rem; font-weight: 700; }

/* ikon di dalam tombol */
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]::before,
.st-key-btn_camera button p::before {
    content: ""; display: inline-block; width: 20px; height: 20px; margin-right: 12px;
    vertical-align: -4px; flex-shrink: 0; background: currentColor;
    -webkit-mask: ICON_IMG center / contain no-repeat; mask: ICON_IMG center / contain no-repeat;
}
.st-key-btn_camera button p::before { -webkit-mask-image: ICON_CAM; mask-image: ICON_CAM; }

/* dua tombol tetap sebaris, termasuk di HP */
[data-testid="stHorizontalBlock"]:has(.st-key-btn_camera):not(:has([data-testid="stHorizontalBlock"])) {
    flex-wrap: nowrap !important; gap: .7rem !important;
}
[data-testid="stHorizontalBlock"]:has(.st-key-btn_camera):not(:has([data-testid="stHorizontalBlock"])) > div {
    min-width: 0 !important; flex: 1 1 0 !important;
}
@media (max-width: 800px) {
    .st-key-btn_camera button p, [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]::after {
        font-size: .85rem !important; }
    [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]::before,
    .st-key-btn_camera button p::before { margin-right: 6px; }
}
/* LAPTOP: tombol "Buka Kamera HP" disembunyikan, pakai tombol Ambil Foto (Kamera) */
@media (hover: hover) and (pointer: fine) {
    [class*="st-key-cam_"] { display: none !important; }
}
/* HP: tombol Ambil Foto (Kamera) disembunyikan, diganti tombol yang langsung membuka kamera HP */
@media (hover: none), (pointer: coarse) {
    .st-key-btn_camera { display: none !important; }
}
.cl-empty { background: #e8efe9; border-radius: 14px; width: 100%; aspect-ratio: 1 / 1; display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: 18px; text-align: center; color: #3d5244; padding: 16px; }
</style>""".replace("ICON_IMG", _mask(I_IMAGE)).replace("ICON_CAM", _mask(I_CAMERA)),
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("photo_source", "upload")
    st.session_state.setdefault("photo_bytes", None)
    st.session_state.setdefault("pick_n", 0)

    def _ambil_file(key):
        f = st.session_state.get(key)
        if f is not None:
            st.session_state.photo_bytes = f.getvalue()
            st.session_state.photo_source = "upload"
            st.session_state.pick_n += 1  # uploader dikosongkan lagi, tombol tetap bersih

    def _buka_kamera():
        st.session_state.photo_source = "camera"
        st.session_state.photo_bytes = None

    left_col, right_col = st.columns(2, gap="large")

    # ---- kiri: kotak foto (atas) + dua tombol (bawah) ----
    with left_col:
        with st.container(border=True):
            top_slot = st.empty()  # preview foto ATAU kamera langsung

            btn_pick, btn_cam = st.columns(2)
            with btn_pick:
                pick_key = f"pick_{st.session_state.pick_n}"
                st.file_uploader(
                    "Pilih Foto", type=["jpg", "jpeg", "png"], label_visibility="collapsed",
                    key=pick_key, on_change=_ambil_file, args=(pick_key,),
                )
            with btn_cam:
                st.button("Ambil Foto (Kamera)", key="btn_camera", on_click=_buka_kamera,
                          use_container_width=True)
                cam_key = f"cam_{st.session_state.pick_n}"
                st.file_uploader(
                    "Buka kamera", type=["jpg", "jpeg", "png"], label_visibility="collapsed",
                    key=cam_key, on_change=_ambil_file, args=(cam_key,),
                )
                components.html(
                    """<script>
                    const fix = () => {
                      try {
                        window.parent.document.querySelectorAll('[class*="st-key-cam_"] input[type=file]')
                          .forEach(i => { i.setAttribute('capture', 'environment'); i.setAttribute('accept', 'image/*'); });
                      } catch (e) {}
                    };
                    fix(); setInterval(fix, 500);
                    </script>""",
                    height=0,
                )

            if st.session_state.photo_source == "camera":
                with top_slot.container():
                    _cl, _cc, _cr = st.columns([1, 2, 1])
                    with _cc:
                        shot = st.camera_input("Ambil foto daun singkong", label_visibility="collapsed")
                st.session_state.photo_bytes = shot.getvalue() if shot is not None else None

                if shot is None:
                    st.caption("Kamera di atas kosong? Izinkan akses kamera di browser lalu muat ulang.")

    image = None
    if st.session_state.photo_bytes:
        try:
            import io
            image = Image.open(io.BytesIO(st.session_state.photo_bytes)).convert("RGB")
        except Exception as exc:
            st.error(f"Gagal membaca gambar: {exc}")
    st.session_state.current_image = image.copy() if image is not None else None

    # Di mode kamera, kotak atas dipakai kamera langsung, jadi tidak ditimpa.
    if st.session_state.photo_source == "upload":
        with top_slot.container():
            _pl, _pc, _pr = st.columns([1, 2, 1])
            with _pc:
                if image is not None:
                    st.image(fixed_photo(image, (800, 800)), use_container_width=True)
                else:
                    st.markdown(
                        '<div class="cl-empty"><div>Belum ada foto</div>'
                        "<div>Pilih foto atau ambil foto dengan kamera di bawah</div></div>",
                        unsafe_allow_html=True,
                    )

    # ---- kanan: info foto + pilihan model + tombol deteksi ----
    with right_col:
        if image is None:
            _t, _b = "Belum ada foto", "Pilih foto daun singkong yang jelas, tidak terlalu gelap, dan fokus."
        else:
            _t = "Foto berhasil dipilih"
            _b = (f"Ukuran gambar: <b>{image.width} × {image.height} piksel</b><br>"
                  "Pastikan daun terlihat jelas dan gejala penyakit tidak tertutup.")
        st.markdown(
            '<div class="soft-panel"><div style="font-size:1.25rem;font-weight:800;color:#17251d;">' + _t + "</div>"
            '<div style="margin-top:4px;line-height:1.5;">' + _b + "</div></div>",
            unsafe_allow_html=True,
        )

        model_choice = st.selectbox(
            "Pilih varian model AI",
            list(MODELS.keys()),
            index=list(MODELS.keys()).index(st.session_state.model_choice),
            format_func=lambda n: MODEL_LABEL[n],
        )
        st.session_state.model_choice = model_choice
        model_info_box(model_choice)
        model_compare()

        if st.button("DETEKSI PENYAKIT", type="primary", use_container_width=True):
            if image is None:
                st.warning("Pilih foto daun singkong terlebih dahulu.")
            elif not model_exists(model_choice):
                st.error(f"Model {model_choice} tidak ditemukan di folder models.")
            else:
                with st.spinner("AI sedang menganalisis gambar..."):
                    try:
                        probs, latency = infer(model_choice, image)
                        idx = int(probs.argmax())
                        class_key = CLASS_NAMES[idx]
                        result = {
                            "waktu": datetime.now(WIB).strftime("%d-%m-%Y %H:%M:%S"),
                            "model": model_choice,
                            "kelas": class_key,
                            "nama": disease_name(class_key),
                            "confidence": float(probs[idx]),
                            "probs": [float(p) for p in probs],
                            "latency": float(latency),
                            "image": image.copy(),
                        }
                        st.session_state.last_result = result
                        add_history(result.copy())
                        st.session_state.history = load_history()
                        go_to("Hasil Deteksi")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Terjadi kesalahan saat menjalankan model: {exc}")

    if image is None:
        st.markdown(
            """
            <div class="soft-panel" style="margin-top:.8rem;">
                <h3 style="display:flex;align-items:center;gap:10px;">""" + icon(I_BULB, 26, "#2e8b3e") + """Tips mengambil foto</h3>
                <ul>
                    <li>Pastikan daun singkong menjadi objek utama.</li>
                    <li>Gunakan pencahayaan yang cukup.</li>
                    <li>Hindari foto yang buram atau terlalu jauh.</li>
                    <li>Jika ada gejala, pastikan bagian tersebut terlihat jelas.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# HALAMAN 3 - HASIL DETEKSI
# =========================================================
elif selected_page == "Hasil Deteksi":
    result = st.session_state.last_result
    back_button("Mulai Analisis", "Kembali ke Analisis")
    if result is None:
        info_box("Belum ada hasil analisis. Silakan pilih foto terlebih dahulu.")
        if st.button("Mulai Analisis"):
            go_to("Mulai Analisis")
            st.rerun()
    else:
        class_key = result["kelas"]
        detail = INFO[class_key]
        color = detail.get("warna", "#16834a")

        page_title("Hasil Deteksi Penyakit", I_FLASK)
        st.caption(f"Waktu analisis: {result['waktu']}")

        image_col, result_col = st.columns([1, 1.15], gap="large")
        with image_col:
            photo_slot = st.empty()
            show_heat = st.toggle(
                "Tampilkan area fokus model",
                value=False,
            )
            shown = False
            if show_heat:
                try:
                    with st.spinner("Menghitung area fokus model..."):
                        base, heat = occlusion_map(
                            load_classifier(MODELS[result["model"]]),
                            result["image"],
                            CLASS_NAMES.index(class_key),
                        )
                    focus_img = overlay(base, heat)
                    try:
                        if not hasattr(focus_img, "resize"):
                            focus_img = Image.fromarray(np.asarray(focus_img).astype("uint8"))
                        focus_img = focus_img.convert("RGB").resize(result["image"].size)
                    except Exception:
                        pass
                    photo_slot.image(
                        fixed_photo(focus_img),
                        caption="Area fokus model (bagian yang memengaruhi keputusan)",
                        use_container_width=True,
                    )
                    shown = True
                except Exception as exc:
                    st.warning(f"Visualisasi area fokus tidak dapat ditampilkan: {exc}")
            if not shown:
                photo_slot.image(fixed_photo(result["image"]), caption="Foto yang dianalisis", use_container_width=True)

        with result_col:
            st.markdown(
                f"""
                <div class="result-card" style="background:{color};">
                    <div class="small-label">Hasil prediksi model</div>
                    <h2>{result['nama']}</h2>
                    <div class="result-confidence">{result['confidence'] * 100:.1f}%</div>
                    <div class="small-label">Tingkat keyakinan model</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            _ragu = cek_foto(result["probs"])
            if _ragu:
                st.warning(_ragu)
            else:
                st.success("Model memiliki tingkat keyakinan yang cukup pada prediksi ini.")

            m1, m2, m3 = st.columns(3)
            m1.metric("Varian", result["model"])
            m2.metric("Latensi", f"{result['latency']:.1f} ms")
            m3.metric("Ukuran model", f"{size_mb(result['model']):.2f} MB")

            st.markdown("#### Probabilitas per kelas")
            st.altair_chart(prob_chart(result["probs"]), use_container_width=True)

        st.markdown("### Gejala yang terkait")
        st.markdown(f'<div class="info-card">{detail.get("gejala", "-")}</div>', unsafe_allow_html=True)
        st.markdown("### Saran penanganan")
        st.markdown(f'<div class="info-card">{detail.get("saran", "-")}</div>', unsafe_allow_html=True)

        st.caption("Catatan: hasil AI merupakan informasi pendukung keputusan, bukan diagnosis final.")
        if st.button("Analisis Foto Lain"):
            go_to("Mulai Analisis")
            st.rerun()


# =========================================================
# HALAMAN 4 - INFORMASI DAUN
# =========================================================
elif selected_page == "Informasi Daun":
    back_button("Beranda", "Kembali ke Beranda")
    page_title("Informasi Daun Singkong", I_BOOK)
    st.write(
        "Kenali beberapa kelas yang digunakan oleh model Cassava Leaf Doctor. "
        "Informasi gejala dan saran berikut diambil dari basis informasi aplikasi."
    )

    for start in range(0, len(CLASS_NAMES), 2):
        cols = st.columns(2)
        for col, key in zip(cols, CLASS_NAMES[start:start + 2]):
            with col:
                show_disease_card(key)
        st.write("")

    info_box("Gunakan hasil analisis sebagai pendukung pengamatan. Untuk kepastian kondisi tanaman, lakukan pemeriksaan langsung.")


# =========================================================
# HALAMAN 5 - RIWAYAT ANALISIS
# =========================================================
elif selected_page == "Riwayat Analisis":
    back_button("Beranda", "Kembali ke Beranda")
    page_title("Riwayat Analisis", I_HISTORY)
    st.session_state.history = load_history()
    st.caption("Riwayat tersimpan sampai Anda menghapusnya. Klik satu baris pada tabel untuk melihat foto dan detailnya.")

    if st.session_state.pop("history_deleted", False):
        st.toast("Seluruh riwayat berhasil dihapus.", icon="✅")

    if not st.session_state.history:
        info_box("Belum ada riwayat analisis. Hasil deteksi yang berhasil akan muncul di halaman ini.")
    else:
        history = st.session_state.history
        total = len(history)

        rows = []
        for item in history:
            rows.append({
                "Waktu": item["waktu"],
                "Hasil Prediksi": item["nama"],
                "Keyakinan": f"{item['confidence'] * 100:.1f}%",
                "Model": item["model"],
                "Latensi": f"{item['latency']:.1f} ms",
            })

        # Tabel yang BISA DIKLIK: klik satu baris -> foto & detail di bawah ikut berganti.
        # (baris dipilih lewat kotak centang di kiri tabel; di HP cukup ketuk kotaknya)
        sel_idx = 0
        picked = []
        try:
            event = st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True,
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="hist_table",
            )
            picked = list(event.selection.rows)
        except TypeError:
            # Streamlit versi lama (belum ada pilih-baris): pakai kotak pilihan biasa
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            sel_idx = st.selectbox(
                "Pilih riwayat",
                range(total),
                format_func=lambda i: f"{history[i]['waktu']} · {history[i]['nama']}",
            )
        if picked:
            sel_idx = picked[0]
        sel_idx = max(0, min(int(sel_idx), total - 1))
        item = history[sel_idx]

        st.markdown("#### Lihat detail riwayat")
        if not picked:
            st.caption("Menampilkan analisis terbaru. Klik baris lain pada tabel untuk berpindah.")

        a, b = st.columns([1, 1.2], gap="large")
        with a:
            st.image(fixed_photo(item["image"]), caption=item["waktu"], use_container_width=True)
        with b:
            st.subheader(item["nama"])
            m1, m2 = st.columns(2)
            m1.metric("Keyakinan model", f"{item['confidence'] * 100:.1f}%")
            m2.metric("Latensi", f"{item['latency']:.1f} ms")
            st.write(f"Model: **{item['model']}**")
            st.write(f"Waktu: **{item['waktu']}**")
            probs = item.get("probs")
            if probs and len(probs) == len(CLASS_NAMES):
                st.markdown("##### Probabilitas per kelas")
                st.altair_chart(prob_chart(probs), use_container_width=True)

        if st.button("Hapus seluruh riwayat"):
            confirm_delete_history()

        # fallback konfirmasi inline kalau versi Streamlit belum punya dialog
        if _dialog is None and st.session_state.get("confirm_delete_inline"):
            st.warning("Yakin hapus seluruh riwayat? Tindakan ini tidak bisa dibatalkan.")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Batal", key="del_cancel_inline", use_container_width=True):
                    st.session_state.confirm_delete_inline = False
                    st.rerun()
            with c2:
                if st.button("Ya, Hapus", key="del_confirm_inline", use_container_width=True):
                    st.session_state.history = []
                    clear_history()
                    st.session_state.confirm_delete_inline = False
                    st.session_state.history_deleted = True
                    st.rerun()


# =========================================================
# HALAMAN 6 - EVALUASI MODEL
# =========================================================
elif selected_page == "Evaluasi Model":
    back_button("Beranda", "Kembali ke Beranda")
    page_title("Evaluasi dan Perbandingan Model", I_CHART)
    st.caption("Perbandingan performa model FP32, FP16, dan Int8.")
    explain_box(
        "Cara membaca halaman ini",
        "Halaman ini menunjukkan seberapa baik AI mengenali penyakit daun singkong, dan membandingkan "
        "tiga versinya. FP32, FP16, dan Int8 adalah <b>model yang sama</b> dengan ukuran file berbeda. "
        "Akurasinya hampir sama, yang paling berbeda adalah ukuran, kecepatan, dan pemakaian memori.",
    )

    bench = os.path.join(EVAL, "benchmark_final.csv")
    if os.path.isfile(bench):
        st.markdown("#### Benchmark model")
        st.caption(
            "Accuracy: persentase tebakan yang benar. Macro-F1: nilai rata-rata untuk semua kelas penyakit "
            "(0 sampai 1, makin tinggi makin baik). Latensi: waktu untuk memproses satu foto (makin kecil makin cepat). "
            "Ukuran dan RAM: makin kecil makin ringan. Sama dgn FP32: seberapa mirip hasilnya dengan FP32."
        )
        st.dataframe(pd.read_csv(bench), use_container_width=True, hide_index=True)
    else:
        st.warning("File evaluation/benchmark_final.csv tidak ditemukan.")

    st.markdown("#### Precision, Recall, dan F1 per penyakit")
    st.caption("Precision: dari semua foto yang ditebak sebagai penyakit ini, berapa persen yang benar. Recall: dari semua foto yang memang penyakit ini, berapa persen yang berhasil ditemukan AI. F1-Score: gabungan keduanya (0 sampai 1, makin tinggi makin baik). Dihitung dari confusion matrix model FP32.")
    st.dataframe(class_report(), use_container_width=True, hide_index=True)

    cm_col, history_col = st.columns(2, gap="large")
    with cm_col:
        st.markdown("#### Confusion Matrix")
        st.caption(
            "Setiap baris adalah penyakit yang sebenarnya, setiap kolom adalah tebakan AI. Angka di diagonal "
            "(dari kiri atas ke kanan bawah) adalah tebakan yang benar. Angka di luar diagonal adalah kesalahan, "
            "misalnya satu penyakit yang tertukar dengan penyakit lain."
        )
        cm = os.path.join(EVAL, "confusion_matrix_v2.png")
        if os.path.isfile(cm):
            st.image(cm, use_container_width=True)
        else:
            info_box("confusion_matrix_v2.png tidak ditemukan.")

    with history_col:
        st.markdown("#### Kurva Training")
        st.caption(
            "Proses belajar AI tiap putaran (epoch). tr = data latihan, val = data uji. F1: makin tinggi makin baik. "
            "Loss: makin rendah makin baik. Kalau garis val jauh tertinggal dari garis tr, berarti AI terlalu menghafal data latihan."
        )
        hp = os.path.join(EVAL, "history_v2.json")
        if os.path.isfile(hp):
            try:
                with open(hp, "r", encoding="utf-8") as file:
                    history_data = json.load(file)
                history_df = pd.DataFrame(history_data)
                history_df.index = range(1, len(history_df) + 1)
                if {"tr_f1", "val_f1"}.issubset(history_df.columns):
                    st.line_chart(history_df[["tr_f1", "val_f1"]])
                if {"tr_loss", "val_loss"}.issubset(history_df.columns):
                    st.line_chart(history_df[["tr_loss", "val_loss"]])
            except Exception as exc:
                st.warning(f"Gagal membaca data training: {exc}")
        else:
            info_box("history_v2.json tidak ditemukan.")

    st.markdown("#### Ringkasan metrik pengujian")
    st.caption(
        "Akurasi ketiga versi hampir sama (selisih kurang dari 0,3 poin persen), sedangkan ukuran file Int8 paling kecil."
    )
    metric_rows = []
    for name, values in METRIK.items():
        metric_rows.append({
            "Model": name,
            "Accuracy": values[0],
            "Macro-F1": values[1],
            "Ukuran (MB)": round(size_mb(name), 2),
        })
    st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)


# =========================================================
# HALAMAN 7 - PENGATURAN
# =========================================================
elif selected_page == "Pengaturan":
    back_button("Beranda", "Kembali ke Beranda")
    page_title("Pengaturan Aplikasi", I_GEAR)
    st.markdown("### Pilihan model AI")

    selected_model = st.radio(
        "Varian model yang digunakan pada analisis",
        list(MODELS.keys()),
        index=list(MODELS.keys()).index(st.session_state.model_choice),
        format_func=lambda n: MODEL_LABEL[n],
    )
    st.session_state.model_choice = selected_model
    model_info_box(selected_model)
    model_compare()

    cols = st.columns(3)
    for col, name in zip(cols, MODELS):
        with col:
            exists = model_exists(name)
            with st.container(border=True):
                st.markdown(f"**Model {name}**")
                if exists:
                    st.success("File model tersedia")
                    st.metric("Ukuran file", f"{size_mb(name):.2f} MB")
                else:
                    st.error("File model tidak ditemukan")

    st.markdown("### Informasi sistem")
    st.markdown(
        """
        <div class="soft-panel">
            <b>Cassava Leaf Doctor</b><br>
            Sistem klasifikasi penyakit daun singkong berbasis MobileNetV2.
            Model dijalankan melalui ONNX Runtime dan menyediakan varian FP32,
            FP16, serta Int8.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Catatan penggunaan")
    st.write(
        "Hasil prediksi merupakan alat bantu pengamatan. Kualitas foto, pencahayaan, "
        "dan kondisi daun dapat memengaruhi hasil klasifikasi."
    )


# =========================================================
# FOOTER
# =========================================================
st.markdown(
    '<div class="footer">Cassava Leaf Doctor · AI-powered cassava leaf disease detection</div>',
    unsafe_allow_html=True,
)