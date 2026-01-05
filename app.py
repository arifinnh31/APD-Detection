import os
import tempfile
import cv2
import numpy as np
import av
import streamlit as st
from PIL import Image
from ultralytics import YOLO
from moviepy.editor import VideoFileClip
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Sistem Deteksi APD Proyek",
    page_icon="👷",
    layout="wide"
)

st.title("👷 Sistem Pemantau Kepatuhan APD (K3)")
st.markdown("""
**Tugas Besar Visi Komputer - Semester 7**
Sistem ini mendeteksi penggunaan **Helm Safety** dan **Rompi Proyek** secara otomatis dan memberikan status kepatuhan secara real-time.
""")

# ==========================================
# 2. SIDEBAR & MODEL
# ==========================================
st.sidebar.header("⚙️ Pengaturan Model")

@st.cache_resource
def load_model():
    return YOLO('best.pt')

try:
    model = load_model()
    st.sidebar.success("Model berhasil dimuat!")
except Exception as e:
    st.sidebar.error(f"Error memuat model: {e}")
    st.stop()

conf_threshold = st.sidebar.slider(
    "Confidence Threshold (Keyakinan Model)", 
    min_value=0.0, max_value=1.0, value=0.40, step=0.05
)
st.sidebar.info("Tips: Naikkan threshold jika banyak deteksi 'hantu'.")

# ==========================================
# 3. FUNGSI BANTUAN (HELPER FUNCTIONS)
# ==========================================
def get_violation_count(results):
    """Menghitung jumlah pelanggaran dari hasil prediksi YOLO."""
    box_list = results[0].boxes.cls.tolist()
    names = results[0].names
    detected_classes = [names[i] for i in box_list]
    
    violations = 0
    if 'no_helmet' in detected_classes: violations += detected_classes.count('no_helmet')
    if 'no_vest' in detected_classes: violations += detected_classes.count('no_vest')
    return violations

def add_status_overlay(image, violation_count):
    """Menambahkan overlay status (AMAN/BAHAYA) di bagian bawah gambar."""
    if image is None: return image
    h, w = image.shape[:2]
    
    # Tentukan Teks & Warna
    if violation_count > 0:
        text = f"PERINGATAN: Ditemukan {violation_count} Pelanggaran!"
        color = (0, 0, 255)
    else:
        text = "AMAN: Patuh Aturan APD."
        color = (0, 255, 0)

    overlay = image.copy()
    cv2.rectangle(overlay, (0, h - 50), (w, h), (0, 0, 0), -1)
    
    alpha = 0.6
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    
    cv2.putText(image, text, (10, h - 15), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    
    return image

# ==========================================
# 4. TABS APLIKASI
# ==========================================
tab1, tab2, tab3 = st.tabs(["🖼️ Deteksi Gambar", "📹 Deteksi Video", "📡 Webcam Realtime"])

# --- TAB 1: GAMBAR ---
with tab1:
    st.header("Upload Foto Lapangan")
    uploaded_file = st.file_uploader("Pilih gambar...", type=['jpg', 'jpeg', 'png'])

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        original_image = Image.open(uploaded_file)
        
        with col1:
            st.image(original_image, caption='Gambar Asli', use_column_width=True)
        
        if st.button("🔍 Analisis Kepatuhan", key="btn_img"):
            with st.spinner('Sedang menganalisis...'):
                img_array = np.array(original_image)
                img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                
                results = model.predict(img_bgr, conf=conf_threshold)
                res_plotted = results[0].plot()
                v_count = get_violation_count(results)
                final_img = add_status_overlay(res_plotted, v_count)
                final_img_rgb = cv2.cvtColor(final_img, cv2.COLOR_BGR2RGB)
                
                with col2:
                    st.image(final_img_rgb, caption='Hasil Analisis', use_column_width=True)

# --- TAB 2: VIDEO ---
with tab2:
    st.header("Upload Rekaman CCTV/Video")
    video_file = st.file_uploader("Pilih video...", type=['mp4', 'mov', 'avi'])

    if video_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') 
        tfile.write(video_file.read())
        
        st.subheader("Video Asli")
        st.video(tfile.name)
        
        if st.button("▶️ Mulai Proses & Analisis"):
            temp_output = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
            final_output = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
            
            cap = cv2.VideoCapture(tfile.name)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
            out = cv2.VideoWriter(temp_output, fourcc, fps, (width, height))
            
            processing_ui = st.empty()
            
            with processing_ui.container():
                st.divider()
                st.write("### ⚙️ Sedang Memproses Video...")
                progress_bar = st.progress(0)
                image_box = st.empty()
            
            frame_count = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                
                results = model.predict(frame, conf=conf_threshold, verbose=False)
                res_plotted = results[0].plot()
                v_count = get_violation_count(results)
                final_frame = add_status_overlay(res_plotted, v_count)
                
                out.write(final_frame)
                
                try:
                    frame_rgb = cv2.cvtColor(final_frame, cv2.COLOR_BGR2RGB)
                    image_box.image(frame_rgb, caption=f"Processing Frame {frame_count}/{total_frames}", use_column_width=True)
                    frame_count += 1
                    progress_bar.progress(min(frame_count / total_frames, 1.0))
                except Exception:
                    break
            
            cap.release()
            out.release()
            
            with processing_ui.container():
                st.info("🔄 Sedang mengkonversi video agar bisa diputar di web...")
            
            try:
                clip = VideoFileClip(temp_output)
                clip.write_videofile(final_output, codec='libx264', audio=False, logger=None)
                
                processing_ui.empty()
                
                st.success("✅ Proses Selesai!")
                st.subheader("Hasil Akhir Video")
                st.video(final_output)
                
                with open(final_output, 'rb') as f:
                    st.download_button("⬇️ Download Video Hasil", f, "hasil_deteksi_apd.mp4", "video/mp4")
                    
            except Exception as e:
                st.error(f"Gagal konversi: {e}")
                with open(temp_output, 'rb') as f:
                    st.download_button("⬇️ Download Video (Format Asli)", f, "raw_output.mp4")

# --- TAB 3: WEBCAM ---
with tab3:
    st.header("Simulasi CCTV Realtime")
    st.markdown("""
    **Instruksi:**
    1. Klik tombol **START** di bawah.
    2. Izinkan browser mengakses kamera.
    3. Jika di HP, gunakan mode Landscape agar terlihat jelas.
    """)

    # Konfigurasi STUN Server (Penting untuk akses via HP/Internet)
    rtc_configuration = RTCConfiguration(
        {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    )

    def video_frame_callback(frame):
        img = frame.to_ndarray(format="bgr24")
        
        results = model.predict(img, conf=0.40, verbose=False)
        res_plotted = results[0].plot()
        
        v_count = get_violation_count(results)
        final_frame = add_status_overlay(res_plotted, v_count)
        
        return av.VideoFrame.from_ndarray(final_frame, format="bgr24")

    webrtc_streamer(
        key="apd-detection",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=rtc_configuration,
        video_frame_callback=video_frame_callback,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )