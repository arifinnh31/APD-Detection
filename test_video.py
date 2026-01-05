import cv2
from ultralytics import YOLO
import sys

# Konfigurasi
INPUT_VIDEO = "video_sample.mp4"
OUTPUT_VIDEO = "hasil_deteksi_apd.mp4"
MODEL_PATH = "best.pt"

# Load Model
print(f"[INFO] Memuat model dari {MODEL_PATH}...")
model = YOLO(MODEL_PATH)

# Buka Video
cap = cv2.VideoCapture(INPUT_VIDEO)

if not cap.isOpened():
    print(f"[ERROR] Tidak bisa membuka video: {INPUT_VIDEO}")
    sys.exit()

# Ambil properti video
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) # Hitung total frame

# Setup Penyimpan Video
fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (w, h))

print(f"[INFO] Sedang memproses {total_frames} frame...")
print(f"[INFO] Jendela preview dimatikan agar tidak error.")

frame_count = 0

while True:
    ret, frame = cap.read()
    
    if not ret:
        break

    # Proses Deteksi
    results = model.predict(frame, conf=0.50, verbose=False)
    annotated_frame = results[0].plot()

    # Simpan ke file output
    out.write(annotated_frame)
    
    # Progress Bar Sederhana di Terminal
    frame_count += 1
    if frame_count % 10 == 0: # Print setiap 10 frame
        print(f"Processed: {frame_count}/{total_frames} frames", end='\r')

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"\n[SUKSES] Selesai! Video tersimpan di: {OUTPUT_VIDEO}")