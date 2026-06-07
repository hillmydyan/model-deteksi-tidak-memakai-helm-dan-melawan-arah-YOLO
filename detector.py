import cv2
from ultralytics import YOLO
import numpy as np
import time
import os
import database
from sort_tracker import Sort
from wrong_way import is_wrong_way, get_direction_label

# --- KONFIGURASI DETEKSI ---
CONF_THRESHOLD = 0.25  # Diturunkan dari 0.45 → SORT yang memfilter noise
IOU_THRESHOLD = 0.45
MODEL_PATH = 'models/best_helmet_yolo11.pt'
FALLBACK_MODEL = 'yolo11n.pt'
COOLDOWN_TIME = 10  # Detik sebelum orang yang sama bisa dicatat lagi
HOLD_FRAMES = 30     # Jumlah frame tambahan untuk menahan tampilan saat ada pelanggaran (no helmet)

# --- KONFIGURASI SORT TRACKER ---
SORT_MAX_AGE = 30      # Hapus track setelah hilang 30 frame
SORT_MIN_HITS = 3      # Track harus terdeteksi 3 kali berturut sebelum ditampilkan
SORT_IOU_THRESHOLD = 0.3  # Minimum IoU untuk matching

# --- KONFIGURASI OPTIMASI ---
DETECT_EVERY_N = 2     # Deteksi YOLO setiap N frame (hemat CPU untuk Raspberry Pi)
FRAME_WIDTH = 640      # Lebar frame untuk resize

# --- KONFIGURASI DETEKSI LAWAN ARAH ---
WRONG_WAY_COOLDOWN = 15   # Detik cooldown sebelum track yg sama dicatat lagi sebagai lawan arah

# Inisialisasi Database
database.init_db()

# Load Model
if not os.path.exists(MODEL_PATH):
    print(f"Peringatan: Model custom tidak ditemukan di {MODEL_PATH}. Menggunakan fallback: {FALLBACK_MODEL}")
    model = YOLO(FALLBACK_MODEL)
else:
    model = YOLO(MODEL_PATH)

# Dictionary untuk menyimpan kapan terakhir kali track_id tertentu dicatat (mencegah spam database)
last_recorded = {}
# Dictionary terpisah untuk cooldown lawan arah
last_recorded_wrongway = {}

def generate_frame(video_source=None):
    # Jika video_source None, gunakan webcam. Jika ada, gunakan file video.
    cap = cv2.VideoCapture(0 if not video_source else video_source)
    
    if not os.path.exists('static/captures'):
        os.makedirs('static/captures')

    # --- Inisialisasi SORT Tracker ---
    tracker = Sort(
        max_age=SORT_MAX_AGE,
        min_hits=SORT_MIN_HITS,
        iou_threshold=SORT_IOU_THRESHOLD
    )

    # --- Variabel untuk menahan frame pelanggaran ---
    held_frame = None       # Frame yang ditahan (sudah ada anotasi)
    hold_counter = 0        # Sisa jumlah frame yang akan ditahan
    held_violation_type = None  # Jenis pelanggaran yang sedang ditahan
    
    # --- Variabel untuk optimasi frame skipping ---
    frame_count = 0         # Counter frame untuk skip detection
    last_detections = np.empty((0, 6))  # Cache deteksi terakhir

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            if video_source:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                held_frame = None
                hold_counter = 0
                held_violation_type = None
                tracker.reset()  # Reset tracker saat video di-loop
                frame_count = 0
                last_detections = np.empty((0, 6))
                continue
            else:
                break

        # Jika sedang menahan frame pelanggaran, tampilkan frame yang ditahan
        if hold_counter > 0 and held_frame is not None:
            display = held_frame.copy()
            
            # Tentukan teks banner berdasarkan jenis pelanggaran
            if held_violation_type == "wrong_way":
                banner_color = (0, 140, 255)  # Oranye (BGR)
                banner_text = "!! PELANGGARAN TERDETEKSI - LAWAN ARAH !!"
            else:
                banner_color = (0, 0, 200)    # Merah (BGR)
                banner_text = "!! PELANGGARAN TERDETEKSI - TANPA HELM !!"
            
            # Tambahkan banner peringatan berkedip (flash setiap 5 frame)
            if (hold_counter // 5) % 2 == 0:
                banner_h = 40
                overlay = display.copy()
                cv2.rectangle(overlay, (0, 0), (display.shape[1], banner_h), banner_color, -1)
                cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)
                cv2.putText(display, banner_text, 
                           (display.shape[1] // 2 - 250, 28), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            hold_counter -= 1
            
            ret, buffer = cv2.imencode('.jpg', display)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            continue
                
        # Resize untuk performa (lebar 640px, tinggi menyesuaikan aspek rasio asli)
        h, w = frame.shape[:2]
        new_w = FRAME_WIDTH
        new_h = int(h * (new_w / w))
        frame = cv2.resize(frame, (new_w, new_h))
        current_time = time.time()
        frame_count += 1

        # ========================================
        # STEP 1: YOLO Detection (dengan frame skipping untuk optimasi CPU)
        # ========================================
        if frame_count % DETECT_EVERY_N == 0:
            # Jalankan YOLO predict (BUKAN track — SORT yang menangani tracking)
            results = model.predict(frame, verbose=False, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD)
            
            # Format deteksi untuk SORT: [[x1, y1, x2, y2, confidence, class_id], ...]
            detections = []
            if results and len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                class_ids = results[0].boxes.cls.int().cpu().numpy()
                
                for box, conf, cls_id in zip(boxes, confs, class_ids):
                    detections.append([box[0], box[1], box[2], box[3], conf, cls_id])
            
            if len(detections) > 0:
                last_detections = np.array(detections)
            else:
                last_detections = np.empty((0, 6))
        
        # ========================================
        # STEP 2: Update SORT Tracker
        # SORT akan:
        # - Match deteksi dengan tracks yang sudah ada (Hungarian Algorithm)
        # - Predict posisi saat YOLO tidak mendeteksi (Kalman Filter)
        # - Mempertahankan track selama max_age frame tanpa deteksi
        # ========================================
        tracked_objects = tracker.update(last_detections)
        
        # ========================================
        # STEP 3: Gambar bounding box dari hasil SORT (bukan dari YOLO langsung)
        # ========================================
        violation_detected = False
        current_violation_type = None
        
        for obj in tracked_objects:
            x1, y1, x2, y2 = map(int, obj[:4])
            track_id = int(obj[4])
            class_id = int(obj[5])
            conf = obj[6]
            time_since_update = int(obj[7])
            
            # Clamp koordinat agar tidak keluar frame
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(new_w, x2)
            y2 = min(new_h, y2)
            
            # Skip jika box terlalu kecil
            if (x2 - x1) < 10 or (y2 - y1) < 10:
                continue
            
            # Ambil nama class dari model
            class_name = model.names[class_id].lower() if class_id < len(model.names) else 'unknown'
            
            # Filter nama class (antisipasi variasi nama di dataset Roboflow)
            is_no_helmet = any(k in class_name for k in ['no_helmet', 'without', 'naked'])
            is_helmet = any(k in class_name for k in ['helm', 'helmet', 'with_helmet', 'pakai']) and not is_no_helmet
            
            # Tentukan opacity berdasarkan time_since_update
            # Semakin lama tanpa deteksi → semakin transparan (fade out alami)
            if time_since_update == 0:
                opacity = 1.0
            else:
                opacity = max(0.3, 1.0 - (time_since_update / SORT_MAX_AGE))

            # ========================================
            # DETEKSI LAWAN ARAH (berlaku untuk semua pengendara)
            # ========================================
            position_history = tracker.get_position_history(track_id)
            wrong_way, ww_confidence, ww_info = is_wrong_way(position_history)
            dir_label = get_direction_label(position_history)
            
            if wrong_way and (is_helmet or is_no_helmet):
                violation_detected = True
                current_violation_type = "wrong_way"
                
                # Logika Pencatatan Pelanggaran Lawan Arah (Cooldown per track ID)
                if time_since_update == 0:
                    if track_id not in last_recorded_wrongway or (current_time - last_recorded_wrongway[track_id] > WRONG_WAY_COOLDOWN):
                        last_recorded_wrongway[track_id] = current_time
                        
                        # Simpan gambar bukti
                        img_name = f"wrongway_{track_id}_{int(current_time)}.jpg"
                        img_path = os.path.join('static/captures', img_name)
                        cv2.imwrite(img_path, frame)
                        
                        # Simpan ke Database
                        database.add_violation('wrong_way', img_path)
                        print(f"[!] Lawan Arah Tercatat: ID {track_id} (Conf: {ww_confidence:.2f}, {dir_label})")
                
                # UI: Kotak ORANYE untuk Lawan Arah
                color = (0, 140, 255)  # Oranye (BGR)
                status = "" if time_since_update == 0 else " [P]"
                label = f"ID{track_id} LAWAN ARAH {dir_label}{status}"
                thickness = 3
                
                # Gambar bounding box dengan opacity
                if opacity < 1.0:
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)
                    cv2.addWeighted(overlay, opacity, frame, 1 - opacity, 0, frame)
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                
                # Label background
                label_y = max(y1, 25)
                label_w = len(label) * 9 + 10
                cv2.rectangle(frame, (x1, label_y - 25), (x1 + label_w, label_y), color, -1)
                cv2.putText(frame, label, (x1 + 5, label_y - 7), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                # Skip pengecekan helm (prioritas lawan arah)
                continue

            # ========================================
            # DETEKSI HELM (hanya jika TIDAK lawan arah)
            # ========================================
            if is_no_helmet:
                violation_detected = True
                if current_violation_type is None:
                    current_violation_type = "no_helmet"
                
                # Logika Pencatatan Pelanggaran (Cooldown per track ID)
                # Hanya catat jika YOLO benar-benar mendeteksi (time_since_update == 0)
                if time_since_update == 0:
                    if track_id not in last_recorded or (current_time - last_recorded[track_id] > COOLDOWN_TIME):
                        last_recorded[track_id] = current_time
                        
                        # Simpan gambar bukti
                        img_name = f"violation_{track_id}_{int(current_time)}.jpg"
                        img_path = os.path.join('static/captures', img_name)
                        cv2.imwrite(img_path, frame)
                        
                        # Simpan ke Database
                        database.add_violation('no_helmet', img_path)
                        print(f"[!] Pelanggaran Tercatat: ID {track_id} (Conf: {conf:.2f})")
                        
                # UI: Kotak Merah TEBAL untuk Tanpa Helm
                color = (0, 0, 255)
                # Tampilkan status tracking (P = Predicted, jika YOLO miss)
                status = "" if time_since_update == 0 else " [P]"
                label = f"ID{track_id} TANPA HELM {conf:.2f}{status}"
                thickness = 3
                
                # Gambar bounding box dengan opacity
                if opacity < 1.0:
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)
                    cv2.addWeighted(overlay, opacity, frame, 1 - opacity, 0, frame)
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                
                # Label background
                label_y = max(y1, 25)
                label_w = len(label) * 9 + 10
                cv2.rectangle(frame, (x1, label_y - 25), (x1 + label_w, label_y), color, -1)
                cv2.putText(frame, label, (x1 + 5, label_y - 7), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            elif is_helmet:
                # UI: Kotak Hijau untuk Pakai Helm
                color = (0, 255, 0)
                status = "" if time_since_update == 0 else " [P]"
                label = f"ID{track_id} PAKAI HELM {conf:.2f}{status}"
                thickness = 2
                
                if opacity < 1.0:
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)
                    cv2.addWeighted(overlay, opacity, frame, 1 - opacity, 0, frame)
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                
                label_y = max(y1, 25)
                label_w = len(label) * 9 + 10
                cv2.rectangle(frame, (x1, label_y - 25), (x1 + label_w, label_y), color, -1)
                cv2.putText(frame, label, (x1 + 5, label_y - 7), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # Jika ada pelanggaran, simpan frame ini dan mulai menahan
        if violation_detected:
            held_frame = frame.copy()
            hold_counter = HOLD_FRAMES
            held_violation_type = current_violation_type

        # Bersihkan dictionary last_recorded jika terlalu besar (opsional)
        if len(last_recorded) > 1000:
            last_recorded.clear()
        if len(last_recorded_wrongway) > 1000:
            last_recorded_wrongway.clear()

        # Encode gambar ke JPEG untuk streaming
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
               
    cap.release()
