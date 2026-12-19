import os
import time

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from pipeline_korosi import ekstrak_fitur_glcm, pra_proses_dan_roi

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_knn_final.pkl")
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
    "fitur tekstur GLCM, dan prediksi tingkat korosi."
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
config_key = st.sidebar.selectbox(
    "Pilih Konfigurasi Parameter",
    ["K1", "K2", "K3"],
)

if uploaded_file is not None:
    waktu_mulai = time.perf_counter()

    image_pil = Image.open(uploaded_file).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

    img_resized, gray_norm, mask_clean, roi_gray, roi_rgb = pra_proses_dan_roi(
        img_bgr, config_key
    )
    fitur = ekstrak_fitur_glcm(roi_gray, config_key)

    durasi_proses = time.perf_counter() - waktu_mulai

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(
            cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB),
            caption="1. Citra Resize (H=800)",
            use_container_width=True,
        )
    with col2:
        st.image(
            mask_clean,
            caption="2. Mask Segmentasi",
            use_container_width=True,
        )
    with col3:
        st.image(
            roi_rgb,
            caption="3. ROI Paku",
            use_container_width=True,
        )

    st.metric("Waktu Pemrosesan", f"{durasi_proses:.4f} detik")

    if model_knn is not None and all(k in fitur for k in FITUR_MODEL):
        X_input = pd.DataFrame([fitur])[FITUR_MODEL]
        prediksi = str(model_knn.predict(X_input)[0])
        st.success(f"Prediksi Tingkat Korosi ({config_key}): **{prediksi}**")
    elif model_knn is None:
        st.info(
            "File `model_knn_final.pkl` belum ditemukan di folder proyek; "
            "menampilkan hasil ekstraksi fitur saja."
        )

    st.subheader(f"Hasil Ekstraksi Fitur GLCM ({config_key})")
    df_fitur = pd.DataFrame([fitur])
    st.dataframe(df_fitur, use_container_width=True)

    csv_data = df_fitur.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Fitur (CSV)",
        data=csv_data,
        file_name=f"fitur_glcm_{config_key}.csv",
        mime="text/csv",
    )
