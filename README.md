# 👷 Sistem Deteksi APD Proyek (PPE Detection System)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?style=for-the-badge&logo=opencv)

> **Tugas Besar Mata Kuliah Visi Komputer (Computer Vision) - Semester 7**

Sistem ini dikembangkan untuk memantau kepatuhan K3 (Keselamatan dan Kesehatan Kerja) di lingkungan proyek konstruksi secara otomatis. Menggunakan kecerdasan buatan (**YOLOv8**) dan **Computer Vision**, sistem dapat mendeteksi apakah pekerja menggunakan **Helm Safety** dan **Rompi Proyek (Vest)** atau tidak.

## 🌟 Fitur Utama

* **Deteksi Objek Presisi:** Mengenali kelas `helmet`, `vest`, `no_helmet`, dan `no_vest` menggunakan model YOLOv8 Nano yang ringan.
* **Analisis Status Otomatis:** Memberikan label status visual pada hasil deteksi:
    * ✅ **AMAN:** Jika atribut APD lengkap.
    * ⚠️ **PERINGATAN:** Jika terdeteksi pelanggaran.
* **Web-Based Interface:** Antarmuka pengguna berbasis **Streamlit** yang interaktif.
* **Dukungan Multi-Format:**
    * 🖼️ **Gambar:** Upload foto lapangan dan dapatkan hasil analisis instan.
    * 📹 **Video:** Upload rekaman CCTV/Video, sistem akan memproses frame-by-frame dan menghasilkan video output yang bisa diputar di browser (H.264 format).
    * 📡 **Webcam/CCTV:** Dukungan simulasi kamera real-time (via WebRTC) yang kompatibel dengan Laptop dan HP.

## 📂 Struktur Proyek

Berikut adalah struktur file dalam repositori ini:

```text
APD-Detection/
├── 📁 APD-Detection-2/      # Dataset mentah / hasil download Roboflow
├── 📁 runs/                 # Log hasil training YOLO (weights, charts)
├── .gitignore               # Daftar file yang diabaikan git
├── app.py                   # Main Application (Streamlit Web App)
├── best.pt                  # Model YOLOv8 (Weights) hasil training terbaik
├── hasil_deteksi_apd.mp4    # Contoh output video hasil deteksi
├── packages.txt             # Dependencies sistem (Linux libraries) untuk Streamlit Cloud
├── README.md                # Dokumentasi Proyek
├── requirements.txt         # Daftar library Python yang dibutuhkan
├── test_video.py            # Script testing pada video lokal (Tanpa GUI Streamlit)
├── Training_APD.ipynb       # Jupyter Notebook untuk proses Training Model
├── video_sample.mp4         # Video sampel untuk pengujian
├── yolo11n.pt               # Base model (opsional/cadangan)
└── yolov8n.pt               # Base model YOLOv8 Nano (Pre-trained)

```

## 🛠️ Teknologi & Library

* **Core AI:** [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
* **Web Framework:** [Streamlit](https://streamlit.io/)
* **Image Processing:** OpenCV (`cv2`), Pillow
* **Video Conversion:** MoviePy (untuk kompatibilitas browser)
* **Environment:** Python 3.10+ (Anaconda recommended)
* **Hardware Training:** NVIDIA GeForce RTX 4050 Laptop GPU

## 🚀 Cara Instalasi & Menjalankan

### 1. Persiapan Environment

Disarankan menggunakan Anaconda atau Virtual Environment.

```bash
# Clone repository
git clone [https://github.com/username-anda/repo-anda.git](https://github.com/username-anda/repo-anda.git)
cd APD-Detection

# Buat environment baru (Opsional)
conda create -n viskom python=3.10
conda activate viskom

```

### 2. Install Dependencies

Install library yang diperlukan menggunakan `pip`:

```bash
pip install -r requirements.txt

```

### 3. Menjalankan Aplikasi Web (Streamlit)

Ini adalah cara utama untuk mendemokan proyek dengan antarmuka grafis.

```bash
streamlit run app.py

```

Aplikasi akan otomatis terbuka di browser Anda (biasanya di `http://localhost:8501`).

### 4. Menjalankan Testing Video (Script Lokal)

Jika ingin memproses video tanpa membuka web browser:

```bash
python test_video.py

```

Hasil video akan tersimpan sebagai `hasil_deteksi_apd.mp4`.

## 🧠 Proses Training

Model dilatih menggunakan dataset kustom dari Roboflow dengan spesifikasi:

* **Epochs:** 100
* **Batch Size:** 16
* **Img Size:** 640
* **Device:** GPU (0)

Detail proses training dapat dilihat pada file `Training_APD.ipynb`.

## ☁️ Deployment (Streamlit Cloud)

Repo ini sudah menyertakan file konfigurasi untuk deployment:

* `requirements.txt`: Untuk library Python.
* `packages.txt`: Untuk library sistem Linux (`libgl1`, `libglib2.0-0`) yang dibutuhkan OpenCV versi headless.

## 👨‍💻 Author

**Arifin Nurmuhammad Haris**

* **NIM:** 24060122130059
* **Jurusan:** Informatika
* **Universitas:** Universitas Diponegoro

---

*Dibuat untuk memenuhi Tugas Besar Mata Kuliah Visi Komputer.*