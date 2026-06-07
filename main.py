import os
import cv2
import numpy as np
import random
from moviepy import VideoFileClip, vfx
from ultralytics import YOLO
from sort_tracker import Sort
from wrong_way import is_wrong_way, get_direction_label

# Inisialisasi Model Custom (Membaca model yang sudah dirapikan)
model_path = 'models/best_helmet_yolo11.pt'
model = YOLO(model_path)

# --- KONFIGURASI DETEKSI DASAR ---
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

# =====================================================
# KONFIGURASI MODE KAMERA
# =====================================================
# Pilih mode sesuai jarak kamera ke objek:
#   "close"  → Kamera dekat (default, cepat)
#   "far"    → Kamera jauh / angle tinggi (lebih akurat untuk objek kecil, lebih lambat)
#
# Mode "far" menggunakan teknik SAHI (Slicing Aided Hyper Inference):
#   Frame dipotong jadi tile-tile kecil → YOLO jalan di setiap tile
#   → objek kecil (helm jauh) yang cuma 20px di full frame
#     bisa jadi 60-80px di tile → YOLO bisa mendeteksi!
#
# CATATAN: Mode "far" sekitar 3-5x lebih lambat dari "close"
#          karena YOLO dijalankan beberapa kali per frame.
CAMERA_MODE = "far"

# --- Parameter otomatis berdasarkan mode ---
if CAMERA_MODE == "far":
    INFERENCE_IMGSZ = 1280      # Resolusi inferensi 2x lebih tinggi
    CONF_THRESHOLD = 0.35       # Dinaikkan → filter false positive (jalan, pohon, dll)
    SLICE_SIZE = 640            # Ukuran setiap tile (pixel)
    SLICE_OVERLAP = 0.25        # Overlap 25% antar tile (cegah objek terpotong di border)
    NMS_THRESHOLD = 0.5         # NMS threshold untuk hapus duplikat antar tile
    MIN_BOX_SIZE = 5            # Minimum ukuran box (pixel) — lebih kecil untuk objek jauh
    MAX_BOX_SIZE = 200          # Maksimum ukuran box (pixel) — box > ini pasti false positive
    SORT_MAX_AGE = 45           # Lebih sabar menunggu objek kecil muncul kembali
    SORT_MIN_HITS = 2           # Lebih cepat menampilkan track
    SORT_IOU_THRESHOLD = 0.2    # Lebih toleran (box kecil = IoU rendah)
else:  # "close"
    INFERENCE_IMGSZ = 640
    SLICE_SIZE = 640
    SLICE_OVERLAP = 0.25
    NMS_THRESHOLD = 0.5
    MIN_BOX_SIZE = 10
    MAX_BOX_SIZE = 300          # Maksimum ukuran box (pixel)
    SORT_MAX_AGE = 30
    SORT_MIN_HITS = 3
    SORT_IOU_THRESHOLD = 0.3

# Inisialisasi SORT Tracker
sort_tracker = Sort(
    max_age=SORT_MAX_AGE,
    min_hits=SORT_MIN_HITS,
    iou_threshold=SORT_IOU_THRESHOLD
)

print(f"[INFO] Camera Mode: {CAMERA_MODE.upper()}")
print(f"[INFO] Inference Size: {INFERENCE_IMGSZ}px | Conf: {CONF_THRESHOLD}")
print(f"[INFO] SORT: max_age={SORT_MAX_AGE}, min_hits={SORT_MIN_HITS}, iou={SORT_IOU_THRESHOLD}")
if CAMERA_MODE == "far":
    print(f"[INFO] SAHI Sliced Inference: ON (tile={SLICE_SIZE}px, overlap={int(SLICE_OVERLAP*100)}%)")


# =====================================================
# SAHI-Style Sliced Inference
# =====================================================

def nms_merge(detections, iou_threshold=0.5):
    """
    Non-Maximum Suppression per-class untuk menggabungkan deteksi
    dari multiple tiles. Menghapus duplikat di area overlap.
    
    :param detections: List of [x1, y1, x2, y2, confidence, class_id]
    :return: numpy array setelah NMS
    """
    if len(detections) == 0:
        return np.empty((0, 6))
    
    det = np.array(detections)
    boxes = det[:, :4]
    scores = det[:, 4]
    class_ids = det[:, 5]
    
    keep = []
    for cls_id in np.unique(class_ids):
        cls_mask = class_ids == cls_id
        cls_indices = np.where(cls_mask)[0]
        cls_boxes = boxes[cls_mask]
        cls_scores = scores[cls_mask]
        
        # Sort by score descending
        order = cls_scores.argsort()[::-1]
        cls_indices = cls_indices[order]
        cls_boxes = cls_boxes[order]
        
        suppressed = set()
        for i in range(len(cls_boxes)):
            if i in suppressed:
                continue
            keep.append(cls_indices[i])
            
            for j in range(i + 1, len(cls_boxes)):
                if j in suppressed:
                    continue
                # Compute IoU
                xx1 = max(cls_boxes[i][0], cls_boxes[j][0])
                yy1 = max(cls_boxes[i][1], cls_boxes[j][1])
                xx2 = min(cls_boxes[i][2], cls_boxes[j][2])
                yy2 = min(cls_boxes[i][3], cls_boxes[j][3])
                inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
                area_i = (cls_boxes[i][2] - cls_boxes[i][0]) * (cls_boxes[i][3] - cls_boxes[i][1])
                area_j = (cls_boxes[j][2] - cls_boxes[j][0]) * (cls_boxes[j][3] - cls_boxes[j][1])
                iou = inter / (area_i + area_j - inter + 1e-6)
                
                if iou > iou_threshold:
                    suppressed.add(j)
    
    return det[keep]


def _extract_detections(results, offset_x=0, offset_y=0):
    """Helper: Ekstrak deteksi dari YOLO results dan offset koordinat."""
    dets = []
    if results and len(results[0].boxes) > 0:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        class_ids = results[0].boxes.cls.int().cpu().numpy()
        for box, c, cls in zip(boxes, confs, class_ids):
            dets.append([
                box[0] + offset_x, box[1] + offset_y,
                box[2] + offset_x, box[3] + offset_y,
                c, cls
            ])
    return dets


def detect_with_slicing(frame_bgr):
    """
    SAHI-style Sliced Inference:
    1. Jalankan YOLO pada FULL frame (tangkap objek besar)
    2. Potong frame jadi tile-tile overlap (tangkap objek kecil)
    3. Gabungkan semua deteksi + hapus duplikat dengan NMS
    
    :return: numpy array (N, 6) → [[x1, y1, x2, y2, conf, class_id], ...]
    """
    h, w = frame_bgr.shape[:2]
    all_detections = []
    
    # --- 1. Deteksi FULL frame (objek besar & medium) ---
    results = model.predict(frame_bgr, verbose=False, conf=CONF_THRESHOLD,
                            iou=IOU_THRESHOLD, imgsz=INFERENCE_IMGSZ)
    all_detections.extend(_extract_detections(results))
    
    # --- 2. Deteksi per TILE (objek kecil) ---
    step = int(SLICE_SIZE * (1 - SLICE_OVERLAP))
    
    for y_start in range(0, h, step):
        for x_start in range(0, w, step):
            x_end = min(x_start + SLICE_SIZE, w)
            y_end = min(y_start + SLICE_SIZE, h)
            
            # Skip tile terlalu kecil (< 50% ukuran normal)
            if (x_end - x_start) < SLICE_SIZE * 0.5 or (y_end - y_start) < SLICE_SIZE * 0.5:
                continue
            
            tile = frame_bgr[y_start:y_end, x_start:x_end]
            tile_results = model.predict(tile, verbose=False, conf=CONF_THRESHOLD,
                                         iou=IOU_THRESHOLD, imgsz=SLICE_SIZE)
            
            # Map koordinat tile → koordinat full frame
            all_detections.extend(_extract_detections(tile_results, x_start, y_start))
    
    # --- 3. Merge + NMS ---
    return nms_merge(all_detections, NMS_THRESHOLD)


def detect_normal(frame_bgr):
    """Deteksi YOLO standar (untuk kamera dekat)."""
    results = model.predict(frame_bgr, verbose=False, conf=CONF_THRESHOLD,
                            iou=IOU_THRESHOLD, imgsz=INFERENCE_IMGSZ)
    dets = _extract_detections(results)
    if len(dets) > 0:
        return np.array(dets)
    return np.empty((0, 6))


# =====================================================
# DETEKSI PELANGGARAN (YOLO + SORT + Wrong-Way)
# =====================================================

def deteksi_pelanggaran(frame_rgb):
    """Fungsi untuk mendeteksi pelanggaran helm & lawan arah menggunakan model custom + SORT Tracking"""
    # Ubah RGB (dari MoviePy) ke BGR (untuk YOLO/OpenCV) agar prediksi akurat
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    
    # Pilih metode deteksi berdasarkan mode kamera
    if CAMERA_MODE == "far":
        det_array = detect_with_slicing(frame_bgr)
    else:
        det_array = detect_normal(frame_bgr)
    
    # Update SORT Tracker
    tracked_objects = sort_tracker.update(det_array)
    
    # Copy frame agar aman dimodifikasi (Format RGB dari MoviePy untuk dirender kembali)
    out_frame = np.copy(frame_rgb)
    h, w = out_frame.shape[:2]
    
    for obj in tracked_objects:
        x1, y1, x2, y2 = map(int, obj[:4])
        track_id = int(obj[4])
        class_id = int(obj[5])
        conf = obj[6]
        time_since_update = int(obj[7])
        
        # Clamp koordinat agar tidak keluar frame
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        
        # Skip jika box terlalu kecil
        if (x2 - x1) < MIN_BOX_SIZE or (y2 - y1) < MIN_BOX_SIZE:
            continue
        
        # Skip jika box terlalu besar (false positive — jalan, pohon, dll)
        if (x2 - x1) > MAX_BOX_SIZE or (y2 - y1) > MAX_BOX_SIZE:
            continue
        
        class_name = model.names[class_id].lower() if class_id < len(model.names) else 'unknown'
        
        # Filter nama class (antisipasi variasi nama di dataset Roboflow)
        is_no_helmet = any(k in class_name for k in ['no_helmet', 'without', 'naked'])
        is_helmet = any(k in class_name for k in ['helm', 'helmet', 'with_helmet', 'pakai']) and not is_no_helmet
        
        # Status tracking
        status = "" if time_since_update == 0 else " [P]"
        
        # ========================================
        # DETEKSI LAWAN ARAH
        # ========================================
        position_history = sort_tracker.get_position_history(track_id)
        wrong_way, ww_confidence, ww_info = is_wrong_way(position_history)
        dir_label = get_direction_label(position_history)
        
        if wrong_way and (is_helmet or is_no_helmet):
            # Gambar kotak Oranye (RGB) untuk Lawan Arah
            color = (255, 140, 0)
            label = f"ID{track_id} LAWAN ARAH {dir_label}{status}"
            cv2.rectangle(out_frame, (x1, y1), (x2, y2), color, 3)
            label_y = max(y1, 25)
            label_w = len(label) * 9 + 10
            cv2.rectangle(out_frame, (x1, label_y - 25), (x1 + label_w, label_y), color, -1)
            cv2.putText(out_frame, label, (x1 + 5, label_y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            continue  # Skip pengecekan helm
        
        # ========================================
        # DETEKSI HELM (hanya jika TIDAK lawan arah)
        # ========================================
        if is_no_helmet:
            # Gambar kotak Merah (RGB)
            color = (255, 0, 0)
            label = f"ID{track_id} TANPA HELM {conf:.2f}{status}"
            cv2.rectangle(out_frame, (x1, y1), (x2, y2), color, 2)
            label_y = max(y1, 25)
            # Background Label
            label_w = len(label) * 9 + 10
            cv2.rectangle(out_frame, (x1, label_y - 25), (x1 + label_w, label_y), color, -1)
            cv2.putText(out_frame, label, (x1 + 5, label_y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        elif is_helmet:
            # Gambar kotak Hijau (RGB)
            color = (0, 255, 0)
            label = f"ID{track_id} PAKAI HELM {conf:.2f}{status}"
            cv2.rectangle(out_frame, (x1, y1), (x2, y2), color, 2)
            label_y = max(y1, 25)
            # Background Label
            label_w = len(label) * 9 + 10
            cv2.rectangle(out_frame, (x1, label_y - 25), (x1 + label_w, label_y), color, -1)
            cv2.putText(out_frame, label, (x1 + 5, label_y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
    return out_frame

def proses_video(input_file, output_file, start_sec=None, end_sec=None, crop_box=None):
    """
    Fungsi untuk memotong durasi dan area frame video.
    
    :param input_file: Path file video sumber
    :param output_file: Path hasil simpan video
    :param start_sec: Detik mulai (contoh: 5)
    :param end_sec: Detik selesai (contoh: 15)
    :param crop_box: Tuple (x1, y1, x2, y2) untuk area visual
    """
    try:
        if not os.path.exists(input_file):
            print(f"Error: File '{input_file}' tidak ditemukan.")
            return

        # Reset SORT tracker sebelum memproses video baru
        sort_tracker.reset()

        # 1. Load Video
        print(f"--- Memuat video: {input_file} ---")
        clip = VideoFileClip(input_file)

        # 2. Potong Durasi (Trim)
        if start_sec is not None or end_sec is not None:
            print(f"Mencoba memotong durasi: {start_sec}s ke {end_sec}s")
            clip = clip.subclipped(start_sec, end_sec)

        # 3. Potong Area Frame (Crop)
        # Format crop_box: (x1, y1, x2, y2)
        if crop_box:
            print(f"Mencoba memotong area frame: {crop_box}")
            clip = clip.with_effects([vfx.Crop(x1=crop_box[0], y1=crop_box[1], 
                                               x2=crop_box[2], y2=crop_box[3])])
                                               
        # 3.5. Deteksi YOLOv11 + SORT Tracking + Wrong-Way Detection
        print("--- Menerapkan deteksi YOLO + SORT tracking + lawan arah pada setiap frame... ---")
        clip = clip.image_transform(deteksi_pelanggaran)

        # 4. Simpan Hasil
        print("--- Memproses render (mohon tunggu)... ---")
        # Menggunakan codec libx264 yang standar untuk MP4, mempertahankan FPS asli, dan menggunakan multi-thread
        clip.write_videofile(output_file, codec="libx264", audio_codec="aac", fps=clip.fps, threads=4)
        
        # Tutup clip untuk membebaskan memori
        clip.close()
        print(f"--- Selesai! Video disimpan di: {output_file} ---")

    except Exception as e:
        print(f"Terjadi kesalahan: {e}")

# ==========================================
# PENGATURAN PARAMETER DI SINI
# ==========================================
if __name__ == "__main__":
    # Ganti dengan nama file kamu di dalam folder test_assets
    FILE_INPUT = "test_assets/input_video.mp4" 
    FILE_OUTPUT = "test_assets/hasil_deteksi_helm.mp4"

    # Pengaturan Durasi (dalam detik)
    # Set None jika tidak ingin memotong durasi
    MULAI = None 
    SELESAI = None 

    # Pengaturan Crop Visual (x1, y1, x2, y2)
    # x1, y1 adalah koordinat pojok kiri atas
    # x2, y2 adalah koordinat pojok kanan bawah
    # Set None jika tidak ingin memotong frame
    # Contoh: (0, 0, 500, 500) akan mengambil kotak 500x500 dari pojok kiri atas
    AREA_POTONG = None 

    proses_video(FILE_INPUT, FILE_OUTPUT, MULAI, SELESAI, AREA_POTONG)