import os
import time

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from pipeline_korosi import ekstrak_fitur_glcm, pra_proses_dan_roi

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_knn_final.pkl")

# Konfigurasi yang dipakai saat melatih model_knn_final.pkl.
# Samakan dengan output "Konfigurasi terbaik" di notebook (BAGIAN 6, langkah 1).
KONFIGURASI_MODEL = "K1"

FITUR_MODEL = [
    "Hue",
    "Saturation",
    "Value",
    "Contrast",
    "Correlation",
    "Energy",
    "Homogeneity",
]

st.set_page_config(page_title="Analisis Korosi Paku (GLCM)", layout="wide")
st.title("Analisis Tingkat Korosi Paku Besi (GLCM)")
st.write(
    "Unggah foto permukaan paku untuk melihat hasil preprocessing, ROI, "
    "fitur warna HSV dan tekstur GLCM, serta prediksi tingkat korosi."
)


@st.cache_resource
def muat_model_final(path_model: str):
    if not os.path.exists(path_model):
        return None
    return joblib.load(path_model)


model_knn = muat_model_final(MODEL_PATH)

uploaded_file = st.file_uploader(
    "Upload foto paku (.jpg, .jpeg, .png)",
    type=["jpg", "jpeg", "png"],
)

daftar_konfigurasi = ["K1", "K2", "K3"]
config_key = st.sidebar.selectbox(
    "Pilih Konfigurasi Parameter",
    daftar_konfigurasi,
    index=daftar_konfigurasi.index(KONFIGURASI_MODEL),
)
st.sidebar.caption(f"Model KNN dilatih dengan konfigurasi {KONFIGURASI_MODEL}.")

if uploaded_file is not None:
    waktu_mulai = time.perf_counter()

    # Dibaca dengan OpenCV seperti di notebook (cv2.imread), termasuk
    # penyesuaian orientasi EXIF pada foto dari HP.
    data_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    img_bgr = cv2.imdecode(data_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        st.error("Gambar tidak dapat dibaca. Pastikan file berformat JPG/PNG yang valid.")
        st.stop()

    try:
        img_resized, gray_norm, mask_clean, roi_gray, roi_rgb = pra_proses_dan_roi(
            img_bgr, config_key
        )
        # Mask dan ROI warna wajib diberikan agar sama dengan data pelatihan:
        # GLCM hanya pada piksel paku, dan 3 fitur HSV ikut dihitung.
        fitur = ekstrak_fitur_glcm(
            roi_gray, config_key, roi_mask=mask_clean, roi_rgb=roi_rgb
        )
    except ValueError as e:
        st.error(f"Gagal memproses gambar: {e}")
        st.stop()

    durasi_proses = time.perf_counter() - waktu_mulai

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(
            cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB),
            caption="1. Citra Resize (H=800)",
        )
    with col2:
        st.image(mask_clean, caption="2. Mask Segmentasi")
    with col3:
        st.image(roi_rgb, caption="3. ROI Paku")

    st.metric("Waktu Pemrosesan", f"{durasi_proses:.4f} detik")

    if model_knn is None:
        st.info(
            "File `model_knn_final.pkl` belum ditemukan di folder proyek; "
            "menampilkan hasil ekstraksi fitur saja."
        )
    else:
        X_input = pd.DataFrame([fitur])[FITUR_MODEL]
        prediksi = str(model_knn.predict(X_input)[0])
        st.success(f"Prediksi Tingkat Korosi ({config_key}): **{prediksi}**")
        if config_key != KONFIGURASI_MODEL:
            st.warning(
                f"Model dilatih dengan fitur {KONFIGURASI_MODEL}, sedangkan konfigurasi "
                f"yang dipilih {config_key}. Hasil prediksi bisa kurang akurat; "
                f"gunakan {KONFIGURASI_MODEL} untuk prediksi yang sesuai."
            )

    st.subheader(f"Hasil Ekstraksi Fitur HSV dan GLCM ({config_key})")
    df_fitur = pd.DataFrame([fitur])[FITUR_MODEL]
    st.dataframe(df_fitur)

    csv_data = df_fitur.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Fitur (CSV)",
        data=csv_data,
        file_name=f"fitur_hsv_glcm_{config_key}.csv",
        mime="text/csv",
    )
