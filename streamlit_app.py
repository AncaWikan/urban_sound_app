import streamlit as st

# HARUS jadi perintah Streamlit PERTAMA di seluruh script, sebelum import/perintah st. lainnya
st.set_page_config(page_title="Klasifikasi Suara Urban", page_icon="🔊", layout="centered")

import numpy as np
import librosa
from tensorflow.keras.models import load_model

# ============================================================
# KONFIGURASI
# ============================================================
MODEL_PATH = 'cnn_mfcc_best.h5'  # sesuaikan dengan nama file model kamu
TARGET_SR = 22050
TARGET_DURATION = 4.0
N_MFCC = 40
N_FRAMES = 173  # HARUS SAMA PERSIS dengan jumlah frame yang dipakai saat training

CLASS_NAMES = [
    'air_conditioner', 'car_horn', 'children_playing', 'dog_bark',
    'drilling', 'engine_idling', 'gun_shot', 'jackhammer',
    'siren', 'street_music'
]

CLASS_NAMES_DISPLAY = {
    'air_conditioner': 'AC / Pendingin Ruangan',
    'car_horn': 'Klakson Mobil',
    'children_playing': 'Anak-anak Bermain',
    'dog_bark': 'Gonggongan Anjing',
    'drilling': 'Suara Bor',
    'engine_idling': 'Mesin Menyala (Idle)',
    'gun_shot': 'Tembakan',
    'jackhammer': 'Jackhammer / Bor Beton',
    'siren': 'Sirine',
    'street_music': 'Musik Jalanan'
}

# ============================================================
# LOAD MODEL (di-cache supaya tidak reload tiap interaksi user)
# ============================================================
@st.cache_resource
def load_cnn_model():
    return load_model(MODEL_PATH)

model = load_cnn_model()

# ============================================================
# FUNGSI PREPROCESSING (harus identik dengan proses saat training)
# ============================================================
def preprocess_audio(file, target_sr=TARGET_SR, target_duration=TARGET_DURATION):
    y, sr = librosa.load(file, sr=target_sr, mono=True)
    target_length = int(target_sr * target_duration)
    current_length = len(y)

    if current_length > target_length:
        y = y[:target_length]
    elif current_length < target_length:
        y = np.pad(y, (0, target_length - current_length), mode='constant')

    return y, sr


def extract_mfcc(y, sr):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    if mfcc.shape[1] != N_FRAMES:
        if mfcc.shape[1] > N_FRAMES:
            mfcc = mfcc[:, :N_FRAMES]
        else:
            pad_width = N_FRAMES - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode='constant')
    return mfcc


# ============================================================
# UI STREAMLIT
# ============================================================
st.title("🔊 Klasifikasi Suara Urban")
st.write(
    "Aplikasi ini mengklasifikasikan suara lingkungan perkotaan ke dalam 10 kategori "
    "menggunakan model CNN yang dilatih pada dataset **UrbanSound8K**, dengan fitur "
    "**MFCC (Mel-Frequency Cepstral Coefficients)**."
)

with st.expander("Lihat 10 kategori yang bisa dikenali"):
    for cls in CLASS_NAMES:
        st.write(f"- {CLASS_NAMES_DISPLAY[cls]}")

st.divider()

uploaded_file = st.file_uploader("Upload file audio (.wav)", type=['wav'])

if uploaded_file is not None:
    st.audio(uploaded_file, format='audio/wav')

    with st.spinner('Memproses audio dan melakukan prediksi...'):
        try:
            y, sr = preprocess_audio(uploaded_file)
            mfcc = extract_mfcc(y, sr)

            # Reshape sesuai input model: (1, 40, 173, 1)
            mfcc_input = mfcc[np.newaxis, ..., np.newaxis]

            prediction = model.predict(mfcc_input, verbose=0)
            predicted_idx = np.argmax(prediction)
            predicted_class = CLASS_NAMES[predicted_idx]
            confidence = float(np.max(prediction)) * 100

            st.success(f"### Prediksi: {CLASS_NAMES_DISPLAY[predicted_class]}")
            st.write(f"**Tingkat keyakinan:** {confidence:.2f}%")

            st.subheader("Probabilitas per Kelas")
            prob_dict = {
                CLASS_NAMES_DISPLAY[CLASS_NAMES[i]]: float(prediction[0][i])
                for i in range(len(CLASS_NAMES))
            }
            st.bar_chart(prob_dict)

        except Exception as e:
            st.error(f"Terjadi kesalahan saat memproses audio: {e}")
            st.info("Pastikan file yang diupload adalah file audio .wav yang valid.")

st.divider()
st.caption("Model: CNN + MFCC | Dataset: UrbanSound8K | Akurasi validasi: ~80%")