"""
model_utils.py
Fungsi untuk memuat model MobileNetV2 (hasil training di Google Colab)
dan melakukan prediksi terhadap gambar daun singkong yang diunggah user.

Cara pakai setelah training selesai:
1. Letakkan file model (contoh: model_mobilenetv2.h5) ke dalam folder /model
2. Sesuaikan MODEL_PATH di bawah ini jika nama file berbeda
3. Jalankan ulang aplikasi, model akan otomatis terdeteksi dan dipakai

Selama model belum ada, aplikasi tetap bisa dijalankan dan akan menampilkan
hasil prediksi simulasi (dummy) supaya alur website tetap bisa diuji coba.
"""

import os
import random
import numpy as np
from PIL import Image

# ---------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "model_mobilenetv2_finetuned.h5")
IMG_SIZE = (224, 224)

# Urutan class HARUS sama persis dengan urutan folder/label saat training
# (sesuaikan lagi jika urutan class_indices dari Keras berbeda)
# CATATAN: urutan ini disusun berdasarkan classification report hasil evaluasi
# model (urutan alfabetis, sesuai default flow_from_directory). Cek ulang
# dengan print(train_generator.class_indices) di Colab untuk memastikan.
CLASS_NAMES = ["bacterial blight", "brown spot", "green mite", "healthy", "mosaic"]

CLASS_LABELS = {
    "bacterial blight": "Bacterial Blight",
    "brown spot": "Brown Spot",
    "green mite": "Green Mite",
    "healthy": "Daun Sehat (Healthy)",
    "mosaic": "Mosaic Disease",
}


def model_is_available() -> bool:
    """Mengecek apakah file model hasil training sudah tersedia."""
    return os.path.isfile(MODEL_PATH)


def load_trained_model():
    """
    Memuat model Keras (.h5) yang sudah ditraining.
    Menggunakan cache Streamlit supaya model hanya dimuat sekali (bukan di-load
    ulang setiap kali user berinteraksi dengan halaman).
    """
    import streamlit as st
    import tensorflow as tf

    @st.cache_resource(show_spinner=False)
    def _load(path):
        return tf.keras.models.load_model(path)

    return _load(MODEL_PATH)


def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Preprocessing gambar agar sesuai dengan input MobileNetV2.

    PENTING: normalisasi ini HARUS sama persis dengan normalisasi yang
    dipakai saat training di Colab. Training menggunakan:
        ImageDataGenerator(rescale=1./255)
    yaitu skala piksel ke rentang [0, 1]. Karena itu, di sini kita TIDAK
    memakai preprocess_input bawaan MobileNetV2 (yang menskalakan ke
    [-1, 1]) karena itu akan membuat model menerima input dengan skala
    berbeda dari saat training dan bikin hasil prediksi tidak akurat.
    """
    image = image.convert("RGB").resize(IMG_SIZE)
    array = np.array(image).astype("float32") / 255.0  # samakan dengan rescale=1./255 saat training
    array = np.expand_dims(array, axis=0)  # jadi (1, 224, 224, 3)
    return array


def predict(image: Image.Image):
    """
    Melakukan prediksi terhadap satu gambar daun singkong.

    Return:
        label (str)       -> nama penyakit yang terdeteksi (sudah dalam bentuk lengkap)
        confidence (float)-> tingkat keyakinan dalam persen (0-100)
        is_dummy (bool)   -> True jika hasil ini simulasi karena model belum ada
    """
    if model_is_available():
        try:
            model = load_trained_model()
            processed = preprocess_image(image)
            predictions = model.predict(processed, verbose=0)[0]
            idx = int(np.argmax(predictions))
            label_code = CLASS_NAMES[idx]
            confidence = float(predictions[idx]) * 100
            return CLASS_LABELS[label_code], confidence, False
        except Exception as e:
            import traceback
            print(f"[DEBUG] Gagal load/predict model: {e}")
            traceback.print_exc()
            label, confidence = _dummy_prediction()
            return label, confidence, True
    else:
        label, confidence = _dummy_prediction()
        return label, confidence, True


def _dummy_prediction():
    """Menghasilkan prediksi acak sebagai placeholder selama model belum tersedia."""
    label_code = random.choice(CLASS_NAMES)
    confidence = round(random.uniform(65, 97), 2)
    return CLASS_LABELS[label_code], confidence