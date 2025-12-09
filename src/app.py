# src/app.py
import streamlit as st
from ultralytics import YOLO
import cv2
import os
import tempfile
from pathlib import Path

# ================= CONFIG =================
st.set_page_config(
    page_title="TrashDetect Pro",
    page_icon="Recycling symbol",
    layout="centered"
)

# Titre stylé
st.markdown("""
<style>
    .big-title {font-size: 3.5rem !important; font-weight: bold; text-align: center; color: #2E8B57;}
    .count-badge {font-size: 2rem; padding: 0.5rem 1rem; background: #228B22; color: white; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="big-title">TrashDetect Pro</h1>', unsafe_allow_html=True)
st.markdown("**Détection + comptage précis de déchets** (image & vidéo)")

# ================= CHARGEMENT MODÈLE =================
@st.cache_resource
def load_model():
    return YOLO("../runs/trash_detection_gpu_v14/weights/best.pt")

model = load_model()

# ================= SIDEBAR =================
with st.sidebar:
    st.header("Paramètres")
    conf = st.slider("Seuil de confiance", 0.1, 1.0, 0.5, 0.05)
    iou = st.slider("IoU (anti-doublons)", 0.1, 1.0, 0.6, 0.05)
    st.divider()
    st.caption(f"Modèle : best.pt\nPrécision réglée : conf={conf}, iou={iou}")

# ================= UPLOAD =================
uploaded_file = st.file_uploader(
    "Upload une image ou vidéo",
    type=["jpg", "jpeg", "png", "mp4", "mov", "avi","webm"]
)

if uploaded_file:
    # Sauvegarde temporaire
    suffix = Path(uploaded_file.name).suffix
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_file.write(uploaded_file.getbuffer())
    temp_path = temp_file.name
    temp_file.close()

    # ================= INFÉRENCE =================
    with st.spinner("Analyse en cours..."):
        results = model(
            temp_path,
            conf=conf,
            iou=iou,
            save=False,
            stream=False
        )

    # ================= RÉSULTATS =================
    if suffix.lower() in [".mp4", ".mov", ".avi"]:
        # VIDÉO
        video_result = results[0].plot()
        output_video = "output_video.mp4"
        height, width = video_result.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video, fourcc, 30.0, (width, height))
        
        for frame in results:
            annotated = frame.plot()
            out.write(annotated)
        out.release()

        st.video(output_video)
        with open(output_video, "rb") as f:
            st.download_button("Télécharger la vidéo annotée", f, "trash_detected.mp4")

        # Compteur moyen
        counts = [len(r.boxes) for r in results]
        st.markdown(f"<h3 class='count-badge'>Moyenne : {sum(counts)//len(counts)} déchets par frame</h3>", 
                   unsafe_allow_html=True)

    else:
        # IMAGE
        result = results[0]
        annotated = result.plot()
        count = len(result.boxes)

        st.image(annotated, use_column_width=True)
        st.markdown(f"<h2 class='count-badge'>{count} déchet{'s' if count > 1 else ''} détecté{'s' if count > 1 else ''}</h2>", 
                   unsafe_allow_html=True)

        # Téléchargement
        _, encoded = cv2.imencode(".jpg", annotated)
        st.download_button(
            "Télécharger l'image annotée",
            encoded.tobytes(),
            f"trash_{count}_detected.jpg",
            "image/jpeg"
        )

    # Nettoyage
    os.unlink(temp_path)

# ================= FOOTER =================
st.markdown("---")
st.caption("TrashDetect Pro – Projet IA 2025")