"""
app.py
Aplikasi web deteksi penyakit daun singkong (DaunSingkong).
Dibangun dengan Streamlit, model klasifikasi menggunakan CNN MobileNetV2.

Struktur halaman:
- Tentang       : halaman default, berisi panduan pengambilan gambar & tutorial
- Halaman utama : halaman untuk upload gambar dan melihat hasil klasifikasi
"""

import os
import base64
import streamlit as st
from PIL import Image

from utils.model_utils import predict, model_is_available

# ------------------------------------------------------------------
# Konfigurasi halaman
# ------------------------------------------------------------------
st.set_page_config(
    page_title="DaunSingkong",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# CSS custom supaya tampilan menyerupai rancangan wireframe
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        background-color: #fafafa;
        border-right: 1px solid #e6e6e6;
    }
    .sidebar-brand {
        font-size: 1.15rem;
        font-weight: 700;
        color: #1a1a1a;
        padding: 0.25rem 0 1.25rem 0;
    }
    div[data-testid="stSidebarUserContent"] .stButton button {
        width: 100%;
        text-align: left;
        border-radius: 8px;
        border: 1px solid transparent;
        background-color: transparent;
        color: #555;
        font-weight: 500;
        padding: 0.55rem 0.9rem;
        margin-bottom: 0.4rem;
    }
    div[data-testid="stSidebarUserContent"] .stButton button:hover {
        border: 1px solid #d0d0d0;
        color: #111;
    }
    .nav-active button {
        background-color: #ffffff !important;
        border: 1px solid #d9d9d9 !important;
        color: #111 !important;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }
    .upload-box {
        border: 2px dashed #c9c9c9;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        background-color: #fcfcfc;
    }
    .output-card {
        border: 1px solid #eaeaea;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        background-color: #fafafa;
    }
    .rule-item {
        margin-bottom: 0.35rem;
    }
    .contoh-gambar {
        width: 100%;
        height: 260px;
        object-fit: cover;
        border-radius: 8px;
        display: block;
    }
    .badge-benar {
        color: #1e7d34;
        font-weight: 600;
    }
    .badge-salah {
        color: #c0392b;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# State halaman aktif (default: Tentang, sesuai rancangan Bab 3)
# ------------------------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "Tentang"

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

if "hasil_klasifikasi" not in st.session_state:
    st.session_state.hasil_klasifikasi = None


def go_to(page_name: str):
    st.session_state.page = page_name


def render_contoh_gambar(path: str) -> bool:
    """
    Menampilkan gambar contoh dengan ukuran seragam (tinggi tetap, object-fit: cover)
    supaya gambar 'Benar' dan 'Salah' tampil sama besar walau rasio foto aslinya beda.
    Return False jika file tidak ditemukan (supaya caller bisa tampilkan fallback).
    """
    if not os.path.isfile(path):
        return False
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    ext = path.rsplit(".", 1)[-1].lower()
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    st.markdown(
        f'<img class="contoh-gambar" src="data:image/{mime};base64,{encoded}">',
        unsafe_allow_html=True,
    )
    return True


# ------------------------------------------------------------------
# Sidebar navigasi
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-brand">🌿 DaunSingkong</div>', unsafe_allow_html=True)

    for label in ["Tentang", "Halaman utama"]:
        is_active = st.session_state.page == label
        wrapper_class = "nav-active" if is_active else ""
        st.markdown(f'<div class="{wrapper_class}">', unsafe_allow_html=True)
        if st.button(label, key=f"nav_{label}", use_container_width=True):
            go_to(label)
        st.markdown("</div>", unsafe_allow_html=True)

    if not model_is_available():
        st.markdown("---")
        st.warning(
            "Model belum ditemukan di folder `model/`. "
            "Website berjalan dalam mode simulasi sementara model masih dalam tahap training.",
            icon="⚠️",
        )


# ------------------------------------------------------------------
# Halaman: Tentang
# ------------------------------------------------------------------
def halaman_tentang():
    st.title("Tentang website")
    st.caption("Informasi mengenai aplikasi deteksi penyakit daun singkong.")

    with st.container(border=True):
        st.subheader("Cara pengambilan gambar")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<span class="badge-benar">✅ Benar</span>', unsafe_allow_html=True)
            if not render_contoh_gambar("assets/contoh_benar.jpg"):
                st.info("Letakkan contoh gambar yang benar di `assets/contoh_benar.jpg`")
            st.caption("Daun terlihat jelas, fokus, pencahayaan cukup, dan mengisi sebagian besar bingkai foto.")

        with col2:
            st.markdown('<span class="badge-salah">❌ Salah</span>', unsafe_allow_html=True)
            if not render_contoh_gambar("assets/contoh_salah.jpg"):
                st.info("Letakkan contoh gambar yang salah di `assets/contoh_salah.jpg`")
            st.caption("Gambar buram, gelap, terlalu jauh, atau daun tidak terlihat dengan jelas.")

        st.markdown("&nbsp;", unsafe_allow_html=True)
        st.markdown("**Ketentuan pengambilan gambar:**")
        rules = [
            "Gambar tidak boleh blur atau buram.",
            "Pastikan pencahayaan cukup terang, hindari foto yang terlalu gelap.",
            "Foto diambil dari jarak dekat sehingga daun terlihat jelas.",
            "Satu foto cukup menampilkan satu daun sebagai objek utama.",
            "Hindari latar belakang yang terlalu ramai atau mengganggu objek daun.",
            "Format file harus JPG, JPEG, atau PNG dengan ukuran maksimal 5MB.",
        ]
        for r in rules:
            st.markdown(f'<div class="rule-item">• {r}</div>', unsafe_allow_html=True)

    st.write("")

    with st.container(border=True):
        st.subheader("Tutorial penggunaan website")
        steps = [
            "Buka sidebar di sisi kiri layar, lalu pilih menu **Halaman utama**.",
            "Pada halaman utama, unggah foto daun singkong dengan cara menyeret "
            "(drag and drop) file ke kotak unggah, atau klik tombol **Pilih file** "
            "untuk memilih gambar dari perangkat.",
            "Pastikan format file yang diunggah adalah **PNG, JPG, atau JPEG** "
            "dengan ukuran maksimal 5MB.",
            "Setelah gambar berhasil diunggah, pratinjau gambar akan otomatis muncul di layar.",
            "Klik tombol **Klasifikasi** untuk memulai proses deteksi penyakit.",
            "Hasil klasifikasi berupa nama penyakit dan tingkat keyakinan akan "
            "ditampilkan pada bagian output.",
            "Jika ingin mengunggah foto lain, klik **Upload foto lain**. "
            "Jika sudah selesai, klik **Selesai**.",
        ]
        for i, s in enumerate(steps, start=1):
            st.markdown(f"{i}. {s}")

    st.write("")
    if st.button("Kembali", key="btn_kembali_tentang"):
        go_to("Halaman utama")
        st.rerun()


# ------------------------------------------------------------------
# Halaman: Halaman utama
# ------------------------------------------------------------------
def halaman_utama():
    st.title("Deteksi penyakit daun singkong")
    st.caption("Unggah foto daun singkong untuk memulai analisis.")

    uploaded_file = st.file_uploader(
        "Upload foto daun singkong",
        type=["png", "jpg", "jpeg"],
        key=f"uploader_{st.session_state.uploader_key}",
        label_visibility="collapsed",
        help="Format JPG, PNG (maks 5MB)",
    )

    if uploaded_file is not None:
        st.write("")
        st.markdown("**Pratinjau gambar**")
        image = Image.open(uploaded_file)
        st.image(image, width=420)

        st.write("")
        col_spacer, col_btn = st.columns([3, 1])
        with col_btn:
            klasifikasi_clicked = st.button("Klasifikasi", use_container_width=True)

        if klasifikasi_clicked:
            with st.spinner("Menganalisis gambar..."):
                label, confidence, is_dummy = predict(image)
            st.session_state.hasil_klasifikasi = {
                "label": label,
                "confidence": confidence,
                "is_dummy": is_dummy,
            }

    else:
        st.session_state.hasil_klasifikasi = None

    # ---------------- Output ----------------
    st.write("")
    with st.container(border=True):
        st.markdown("**Output**")
        hasil = st.session_state.hasil_klasifikasi

        col_nama, col_keyakinan = st.columns([3, 1])
        with col_nama:
            st.caption("Nama penyakit")
            if hasil:
                st.markdown(f"### {hasil['label']}")
            else:
                st.markdown("### Nama penyakit")

        with col_keyakinan:
            st.caption("Tingkat keyakinan")
            if hasil:
                st.markdown(
                    f"<div style='background-color:#e8f0fe;color:#1a4fd6;"
                    f"padding:6px 14px;border-radius:16px;text-align:center;"
                    f"font-weight:600;'>{hasil['confidence']:.1f}%</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<div style='background-color:#f0f0f0;color:#999;"
                    "padding:6px 14px;border-radius:16px;text-align:center;"
                    "font-weight:600;'>--%</div>",
                    unsafe_allow_html=True,
                )

        if hasil and hasil.get("is_dummy"):
            st.caption(
                "⚠️ Hasil ini adalah simulasi sementara model asli belum tersedia. "
                "Hasil akan otomatis menggunakan model terlatih setelah file model "
                "diletakkan di folder `model/`."
            )

    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Upload foto lain", use_container_width=True):
            st.session_state.uploader_key += 1
            st.session_state.hasil_klasifikasi = None
            st.rerun()
    with col2:
        if st.button("Selesai", use_container_width=True, type="primary"):
            st.session_state.uploader_key += 1
            st.session_state.hasil_klasifikasi = None
            go_to("Tentang")
            st.rerun()


# ------------------------------------------------------------------
# Routing
# ------------------------------------------------------------------
if st.session_state.page == "Tentang":
    halaman_tentang()
else:
    halaman_utama()