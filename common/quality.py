"""Pemeriksaan sederhana: apakah model ragu terhadap foto yang dianalisis?

Hanya MEMBERI PERINGATAN, tidak pernah memblokir analisis (daun sakit parah tetap harus bisa dianalisis).
Dipakai oleh web_app dan desktop_app.
"""
import math

BATAS_KEYAKINAN = 0.60   # tebakan tertinggi di bawah ini = ragu
BATAS_ENTROPI = 0.70     # 0 = sangat yakin, 1 = probabilitas rata di semua kelas
BATAS_SELISIH = 0.20     # selisih tebakan ke-1 dan ke-2 terlalu tipis


def cek_foto(probs):
    """Kembalikan teks peringatan kalau model tampak ragu, atau None kalau aman."""
    p = sorted((float(x) for x in probs), reverse=True)
    if len(p) < 2:
        return None
    n = len(p)
    entropi = -sum(x * math.log(x) for x in p if x > 0) / math.log(n)
    ragu = p[0] < BATAS_KEYAKINAN or entropi > BATAS_ENTROPI or (p[0] - p[1]) < BATAS_SELISIH
    if not ragu:
        return None
    return ("Model tampak ragu pada foto ini. Foto mungkin bukan daun singkong, kurang jelas, atau terlalu jauh, "
            "sehingga hasil di bawah belum tentu akurat. Coba foto daun singkong yang jelas dan dekat.")