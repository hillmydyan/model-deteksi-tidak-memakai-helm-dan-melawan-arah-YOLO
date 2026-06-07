# 🏍️ Deteksi Tidak Memakai Helm & Melawan Arah — YOLOv11

Sistem deteksi pelanggaran lalu lintas berbasis **Computer Vision** menggunakan **YOLOv11** + **SORT Tracker** untuk mendeteksi pengendara motor yang:

1. **Tidak memakai helm** 🪖❌
2. **Melawan arah** (lawan arus lalu lintas) 🚫↩️

## 📋 Fitur Utama

| Fitur | Deskripsi |
|---|---|
| **Deteksi Helm** | Mendeteksi pengendara yang memakai helm vs tidak memakai helm menggunakan model YOLOv11 custom |
| **Deteksi Lawan Arah** | Menganalisis trajectory pergerakan kendaraan untuk mendeteksi arah berlawanan arus |
| **SORT Tracking** | Tracking multi-objek dengan Kalman Filter untuk ID stabil & anti-flicker |
| **Class Voting** | Majority vote dari 10 frame terakhir mencegah label flip-flop |
| **SAHI Slicing** | Mode kamera jauh dengan sliced inference untuk deteksi objek kecil |
| **Web Dashboard** | Monitoring realtime via browser dengan Flask + Chart.js |
| **Video Processing** | Proses video offline dengan MoviePy + anotasi otomatis |

## 🏗️ Arsitektur Sistem

```
┌──────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Input Video │────▶│  YOLOv11     │────▶│  SORT Tracker   │
│  / Webcam    │     │  Detection   │     │  (Kalman Filter)│
└──────────────┘     └──────────────┘     └────────┬────────┘
                                                   │
                          ┌────────────────────────┤
                          ▼                        ▼
                 ┌────────────────┐     ┌──────────────────┐
                 │ Wrong-Way      │     │  Class Voting    │
                 │ Detection      │     │  (Majority Vote) │
                 │ (Trajectory)   │     │  Anti Flip-Flop  │
                 └────────┬───────┘     └────────┬─────────┘
                          │                      │
                          ▼                      ▼
                 ┌─────────────────────────────────────────┐
                 │         Output: Annotated Frame         │
                 │  🟢 Pakai Helm  🔴 Tanpa Helm  🟠 Lawan Arah │
                 └─────────────────────────────────────────┘
```

## 📁 Struktur Project

```
yolo/
├── main.py              # Video processing offline (MoviePy)
├── detector.py          # Deteksi realtime untuk web streaming
├── sort_tracker.py      # SORT Tracker + Kalman Filter
├── wrong_way.py         # Modul deteksi lawan arah
├── app.py               # Web server Flask
├── database.py          # Database SQLite untuk log pelanggaran
├── train_helmet.py      # Script training model YOLOv11
├── requirements.txt     # Dependencies
├── models/              # Model YOLO (.pt) — tidak di-upload ke GitHub
├── static/              # CSS, JS untuk web dashboard
├── templates/           # HTML templates (Flask)
└── test_assets/         # Video input untuk testing
```

## ⚙️ Instalasi

### 1. Clone Repository

```bash
git clone https://github.com/hillmydyan/model-deteksi-tidak-memakai-helm-dan-melawan-arah-YOLO.git
cd model-deteksi-tidak-memakai-helm-dan-melawan-arah-YOLO
```

### 2. Buat Virtual Environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/Mac
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Siapkan Model

Letakkan file model YOLOv11 hasil training di folder `models/`:

```
models/best_helmet_yolo11.pt
```

> **Catatan:** File model `.pt` tidak di-upload ke GitHub karena ukurannya besar. Gunakan script `train_helmet.py` untuk melatih model sendiri, atau hubungi pemilik repository.

## 🚀 Cara Penggunaan

### Mode 1: Video Processing (Offline)

Proses video dan simpan hasil dengan anotasi deteksi:

```bash
python main.py
```

Konfigurasi di `main.py`:

```python
# Pilih mode kamera
CAMERA_MODE = "far"    # "close" untuk kamera dekat, "far" untuk kamera jauh

# File input/output
FILE_INPUT = "test_assets/input_video.mp4"
FILE_OUTPUT = "test_assets/hasil_deteksi_helm.mp4"

# Potong durasi (opsional)
MULAI = None       # Detik mulai (None = dari awal)
SELESAI = None     # Detik selesai (None = sampai akhir)
```

### Mode 2: Web Dashboard (Realtime)

Monitoring deteksi secara realtime via browser:

```bash
python app.py
```

Buka di browser: **http://localhost:5000**

Konfigurasi sumber video di `app.py`:

```python
VIDEO_SOURCE = "test_assets/input_video.mp4"   # atau 0 untuk webcam
```

## 🎯 Parameter Deteksi

### Konfigurasi YOLO

| Parameter | Close Mode | Far Mode | Keterangan |
|---|---|---|---|
| `CONF_THRESHOLD` | 0.25 | 0.35 | Minimum confidence untuk deteksi |
| `INFERENCE_IMGSZ` | 640 | 1280 | Resolusi inferensi |
| `MIN_BOX_SIZE` | 10px | 5px | Ukuran box minimum |
| `MAX_BOX_SIZE` | 300px | 200px | Ukuran box maksimum (filter false positive) |

### Konfigurasi SORT Tracker

| Parameter | Close Mode | Far Mode | Keterangan |
|---|---|---|---|
| `SORT_MAX_AGE` | 30 frame | 45 frame | Track dihapus setelah N frame tanpa deteksi |
| `SORT_MIN_HITS` | 3 frame | 2 frame | Minimum deteksi berturut sebelum track ditampilkan |
| `SORT_IOU_THRESHOLD` | 0.3 | 0.2 | Minimum IoU untuk matching deteksi-tracker |

### Konfigurasi Deteksi Lawan Arah

| Parameter | Default | Keterangan |
|---|---|---|
| `NORMAL_DIRECTION` | `left_to_right` | Arah normal lalu lintas |
| `MIN_HISTORY_FRAMES` | 10 | Minimum frame untuk analisis arah |
| `MIN_DISPLACEMENT` | 30px | Perpindahan minimum agar dianggap bergerak |
| `ANGLE_THRESHOLD` | 120° | Sudut dari arah normal untuk dianggap lawan arah |

## 🔧 Komponen Teknis

### SORT Tracker (`sort_tracker.py`)

Implementasi **Simple Online and Realtime Tracking** (Bewley et al., 2016):

- **Kalman Filter** 7 dimensi: `[x, y, area, aspect_ratio, dx, dy, d_area]`
- **Hungarian Algorithm** untuk optimal matching deteksi ↔ track
- **Exponential Moving Average** untuk smoothing bounding box (anti-jitter)
- **Class Voting** dengan majority vote dari 10 frame terakhir

### Deteksi Lawan Arah (`wrong_way.py`)

- Menyimpan history posisi pusat bounding box (30 posisi terakhir)
- Menghitung vektor perpindahan rata-rata
- Membandingkan sudut vektor pergerakan dengan arah normal lalu lintas
- Confidence score berdasarkan deviasi sudut dari threshold

### SAHI Sliced Inference (Mode Far)

Untuk kamera jarak jauh, frame dipotong menjadi tile-tile overlap:

1. Deteksi pada **full frame** (objek besar & medium)
2. Deteksi pada **setiap tile** 640×640px dengan overlap 25%
3. **NMS per-class** untuk merge dan hapus duplikat antar tile

## 🎨 Tampilan Output

| Warna | Label | Keterangan |
|---|---|---|
| 🟢 Hijau | `PAKAI HELM` | Pengendara terdeteksi memakai helm |
| 🔴 Merah | `TANPA HELM` | Pelanggaran: tidak memakai helm |
| 🟠 Oranye | `LAWAN ARAH` | Pelanggaran: bergerak melawan arus |

Format label: `ID{track_id} {STATUS} {confidence} {[P] jika prediksi}`

## 📊 Tech Stack

- **YOLOv11** — Object detection (Ultralytics)
- **SORT** — Multi-object tracking dengan Kalman Filter
- **OpenCV** — Image processing & video I/O
- **MoviePy** — Video editing & frame-by-frame processing
- **Flask** — Web server untuk dashboard monitoring
- **SQLite** — Database logging pelanggaran
- **SciPy** — Hungarian Algorithm (linear_sum_assignment)
- **FilterPy** — Kalman Filter implementation

## 📄 Lisensi

Project ini dibuat untuk keperluan akademik.

---

<p align="center">
  <b>Dibuat dengan ❤️ menggunakan YOLOv11 + SORT Tracker</b>
</p>
