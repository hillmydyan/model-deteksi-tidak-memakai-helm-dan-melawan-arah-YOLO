"""
SORT Tracker — Simple Online and Realtime Tracking
=====================================================
Implementasi SORT tracking untuk sistem deteksi helm.

Komponen utama:
1. KalmanBoxTracker  → Kalman Filter untuk single object tracking
2. Sort              → Main tracker (matching + management)

Referensi: Bewley et al. "Simple Online and Realtime Tracking" (2016)
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter


def iou_batch(bb_detections, bb_trackers):
    """
    Menghitung IoU (Intersection over Union) antara dua set bounding boxes.
    
    :param bb_detections: numpy array (N, 4) → deteksi [x1, y1, x2, y2]
    :param bb_trackers:   numpy array (M, 4) → tracker [x1, y1, x2, y2]
    :return: IoU matrix (N, M)
    """
    # Expand dimensi agar bisa broadcasting
    # bb_detections: (N, 1, 4), bb_trackers: (1, M, 4)
    det = np.expand_dims(bb_detections, axis=1)
    trk = np.expand_dims(bb_trackers, axis=0)

    # Koordinat intersection
    xx1 = np.maximum(det[..., 0], trk[..., 0])
    yy1 = np.maximum(det[..., 1], trk[..., 1])
    xx2 = np.minimum(det[..., 2], trk[..., 2])
    yy2 = np.minimum(det[..., 3], trk[..., 3])

    # Area intersection
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    intersection = w * h

    # Area masing-masing box
    area_det = (det[..., 2] - det[..., 0]) * (det[..., 3] - det[..., 1])
    area_trk = (trk[..., 2] - trk[..., 0]) * (trk[..., 3] - trk[..., 1])

    # IoU = intersection / union
    union = area_det + area_trk - intersection
    iou = np.where(union > 0, intersection / union, 0.0)

    return iou


def convert_bbox_to_z(bbox):
    """
    Konversi bounding box [x1, y1, x2, y2] ke measurement vector [x, y, s, r].
    
    x, y = pusat box
    s     = area (luas)
    r     = aspect ratio (lebar / tinggi)
    """
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w / 2.0
    y = bbox[1] + h / 2.0
    s = w * h       # area
    r = w / float(h + 1e-6)  # aspect ratio (tambah epsilon agar aman)
    return np.array([x, y, s, r]).reshape((4, 1))


def convert_x_to_bbox(x):
    """
    Konversi state vector [x, y, s, r] kembali ke bounding box [x1, y1, x2, y2].
    """
    w = np.sqrt(max(x[2] * x[3], 0))  # sqrt(area * ratio) = width
    h = x[2] / (w + 1e-6)              # area / width = height
    return np.array([
        x[0] - w / 2.0,   # x1
        x[1] - h / 2.0,   # y1
        x[0] + w / 2.0,   # x2
        x[1] + h / 2.0    # y2
    ]).flatten()


class KalmanBoxTracker:
    """
    Kalman Filter tracker untuk single bounding box.
    
    State vector (7 dimensi):
        [x, y, s, r, dx, dy, ds]
        x, y  = posisi pusat
        s     = area (luas)
        r     = aspect ratio
        dx, dy, ds = velocity (kecepatan perubahan)
    
    Measurement vector (4 dimensi):
        [x, y, s, r]
    """
    
    # Counter global untuk ID unik
    count = 0

    def __init__(self, bbox, class_id=0, confidence=0.0):
        """
        Inisialisasi tracker dengan bounding box pertama.
        
        :param bbox:       [x1, y1, x2, y2]
        :param class_id:   ID kelas deteksi (0=helmet, 1=no_helmet, dll)
        :param confidence: Confidence score terakhir
        """
        # --- Inisialisasi Kalman Filter ---
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        
        # Transition matrix (model pergerakan linear)
        # State berikutnya = state sekarang + velocity * dt
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],  # x = x + dx
            [0, 1, 0, 0, 0, 1, 0],  # y = y + dy
            [0, 0, 1, 0, 0, 0, 1],  # s = s + ds
            [0, 0, 0, 1, 0, 0, 0],  # r = r (constant)
            [0, 0, 0, 0, 1, 0, 0],  # dx = dx (constant velocity model)
            [0, 0, 0, 0, 0, 1, 0],  # dy = dy
            [0, 0, 0, 0, 0, 0, 1],  # ds = ds
        ])
        
        # Measurement matrix (kita hanya observasi x, y, s, r)
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ])
        
        # Measurement noise (uncertainty dari deteksi YOLO)
        self.kf.R[2:, 2:] *= 10.0  # Area dan aspect ratio lebih noisy
        
        # Initial covariance (uncertainty tinggi untuk velocity karena belum ada data)
        self.kf.P[4:, 4:] *= 1000.0   # Velocity sangat uncertain di awal
        self.kf.P *= 10.0              # Overall uncertainty awal
        
        # Process noise
        self.kf.Q[-1, -1] *= 0.01     # ds (perubahan area) relatif kecil
        self.kf.Q[4:, 4:] *= 0.01     # Velocity noise kecil
        
        # Set initial state dari bounding box pertama
        self.kf.x[:4] = convert_bbox_to_z(bbox)
        
        # --- Metadata Tracking ---
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        
        self.time_since_update = 0   # Berapa frame sejak terakhir di-update YOLO
        self.hits = 0                # Total berapa kali berhasil di-match dengan deteksi
        self.hit_streak = 0          # Berapa frame berturut-turut terdeteksi (untuk min_hits)
        self.age = 0                 # Umur track (total frame)
        
        self.class_id = class_id      # Class stabil (hasil voting)
        self.confidence = confidence  # Confidence terakhir
        
        # --- Class Voting (mencegah label flip-flop) ---
        self.class_history = [class_id] * 3  # Isi awal dengan class pertama
        self.max_class_history = 10          # Simpan 10 deteksi terakhir untuk voting
        self.confidence_history = [confidence] * 3  # Confidence history seiring class
        
        # --- Smoothing State (Exponential Moving Average) ---
        self.smooth_bbox = np.array(bbox, dtype=np.float64)  # Posisi yang sudah di-smooth
        
        # --- Position History (untuk deteksi lawan arah) ---
        self.position_history = []   # List of (cx, cy) posisi pusat
        self.max_history = 30        # Simpan 30 posisi terakhir

    def update(self, bbox, class_id=None, confidence=None):
        """
        Update tracker dengan deteksi baru dari YOLO.
        Dipanggil saat YOLO berhasil mendeteksi objek ini.
        """
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        
        # Update Kalman Filter dengan measurement baru
        self.kf.update(convert_bbox_to_z(bbox))
        
        # Update class dengan voting (mencegah label berubah karena 1 frame salah)
        if class_id is not None:
            self.class_history.append(class_id)
            if len(self.class_history) > self.max_class_history:
                self.class_history.pop(0)
            
            if confidence is not None:
                self.confidence_history.append(confidence)
                if len(self.confidence_history) > self.max_class_history:
                    self.confidence_history.pop(0)
            
            # Majority vote: pilih class yang paling sering muncul
            from collections import Counter
            vote = Counter(self.class_history)
            voted_class = vote.most_common(1)[0][0]
            self.class_id = voted_class
            
            # Confidence = rata-rata confidence dari class yang menang vote
            if confidence is not None:
                matching_confs = [
                    c for cls, c in zip(self.class_history, self.confidence_history)
                    if cls == voted_class
                ]
                self.confidence = sum(matching_confs) / len(matching_confs) if matching_confs else confidence

    def predict(self):
        """
        Prediksi posisi di frame berikutnya menggunakan Kalman Filter.
        Dipanggil setiap frame (baik ada deteksi maupun tidak).
        
        :return: Bounding box prediksi [x1, y1, x2, y2]
        """
        # Cegah area menjadi negatif
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] *= 0.0
        
        self.kf.predict()
        self.age += 1
        
        # Reset hit streak jika sudah tidak terdeteksi
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        
        # Konversi state ke bounding box
        predicted_bbox = convert_x_to_bbox(self.kf.x)
        
        # Exponential smoothing untuk anti-jitter
        alpha = 0.7  # Semakin tinggi → semakin responsif, semakin rendah → semakin smooth
        self.smooth_bbox = alpha * predicted_bbox + (1 - alpha) * self.smooth_bbox
        
        # Simpan posisi pusat ke history (untuk deteksi lawan arah)
        cx = (self.smooth_bbox[0] + self.smooth_bbox[2]) / 2.0
        cy = (self.smooth_bbox[1] + self.smooth_bbox[3]) / 2.0
        self.position_history.append((cx, cy))
        if len(self.position_history) > self.max_history:
            self.position_history.pop(0)
        
        return self.smooth_bbox

    def get_state(self):
        """
        Ambil posisi bounding box saat ini (sudah di-smooth).
        
        :return: Bounding box [x1, y1, x2, y2]
        """
        return self.smooth_bbox


class Sort:
    """
    SORT Tracker — Mengelola multiple object tracking.
    
    Workflow setiap frame:
    1. Predict posisi semua tracked objects (Kalman)
    2. Match deteksi YOLO dengan tracked objects (Hungarian + IoU)
    3. Update matched tracks
    4. Buat track baru untuk deteksi yang tidak match
    5. Hapus track yang sudah terlalu lama hilang
    
    :param max_age:       Hapus track setelah miss selama N frame (default: 30)
    :param min_hits:      Track harus terdeteksi N kali berturut sebelum ditampilkan (default: 3)
    :param iou_threshold: Minimum IoU untuk dianggap match (default: 0.3)
    """
    
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []  # List of KalmanBoxTracker

    def update(self, detections=np.empty((0, 6))):
        """
        Update tracker dengan deteksi baru.
        
        :param detections: numpy array (N, 6) → [[x1, y1, x2, y2, confidence, class_id], ...]
                           Jika tidak ada deteksi, kirim array kosong.
        :return: numpy array (M, 7) → [[x1, y1, x2, y2, track_id, class_id, confidence], ...]
        """
        # ========================================
        # STEP 1: Predict posisi semua tracker
        # ========================================
        predicted_boxes = np.zeros((len(self.trackers), 4))
        to_delete = []
        
        for i, trk in enumerate(self.trackers):
            pos = trk.predict()
            predicted_boxes[i] = pos
            
            # Hapus tracker yang prediksinya menghasilkan NaN
            if np.any(np.isnan(pos)):
                to_delete.append(i)
        
        # Hapus tracker bermasalah (iterasi dari belakang agar index tidak geser)
        for i in reversed(to_delete):
            self.trackers.pop(i)
        predicted_boxes = np.delete(predicted_boxes, to_delete, axis=0)

        # ========================================
        # STEP 2: Match deteksi dengan tracker
        # ========================================
        matched, unmatched_dets, unmatched_trks = self._associate_detections(
            detections, predicted_boxes
        )

        # ========================================
        # STEP 3: Update matched trackers
        # ========================================
        for det_idx, trk_idx in matched:
            self.trackers[trk_idx].update(
                bbox=detections[det_idx, :4],
                class_id=int(detections[det_idx, 5]),
                confidence=detections[det_idx, 4]
            )

        # ========================================
        # STEP 4: Buat tracker baru untuk unmatched detections
        # ========================================
        for det_idx in unmatched_dets:
            new_tracker = KalmanBoxTracker(
                bbox=detections[det_idx, :4],
                class_id=int(detections[det_idx, 5]),
                confidence=detections[det_idx, 4]
            )
            self.trackers.append(new_tracker)

        # ========================================
        # STEP 5: Hapus tracker yang sudah terlalu lama hilang
        # ========================================
        results = []
        trackers_to_keep = []
        
        for trk in self.trackers:
            bbox = trk.get_state()
            
            # Tampilkan track jika:
            # 1. Sudah cukup sering terdeteksi (hit_streak >= min_hits), ATAU
            # 2. Track masih baru (age <= min_hits) — beri kesempatan
            # DAN track belum terlalu lama hilang (time_since_update < max_age)
            if trk.time_since_update < self.max_age:
                if trk.hit_streak >= self.min_hits or trk.age <= self.min_hits:
                    results.append(np.concatenate([
                        bbox,                          # [x1, y1, x2, y2]
                        [trk.id + 1],                  # track_id (mulai dari 1)
                        [trk.class_id],                # class_id
                        [trk.confidence],              # confidence
                        [trk.time_since_update]        # frames sejak terakhir terdeteksi
                    ]))
                trackers_to_keep.append(trk)
        
        self.trackers = trackers_to_keep
        
        if len(results) > 0:
            return np.array(results)
        return np.empty((0, 8))

    def _associate_detections(self, detections, predicted_boxes):
        """
        Matching deteksi YOLO dengan tracked objects menggunakan
        Hungarian Algorithm + IoU.
        
        :return: (matched_pairs, unmatched_detections, unmatched_trackers)
        """
        if len(self.trackers) == 0:
            return (
                np.empty((0, 2), dtype=int),
                np.arange(len(detections)),
                np.empty(0, dtype=int)
            )
        
        if len(detections) == 0:
            return (
                np.empty((0, 2), dtype=int),
                np.empty(0, dtype=int),
                np.arange(len(self.trackers))
            )

        # Hitung IoU matrix antara semua deteksi dan semua prediksi
        iou_matrix = iou_batch(detections[:, :4], predicted_boxes)
        
        # Hungarian Algorithm untuk optimal matching (minimize cost = maximize IoU)
        if iou_matrix.size > 0:
            # linear_sum_assignment minimizes cost, jadi kita negate IoU
            row_indices, col_indices = linear_sum_assignment(-iou_matrix)
            matched_indices = np.stack([row_indices, col_indices], axis=1)
        else:
            matched_indices = np.empty((0, 2), dtype=int)
        
        # Pisahkan unmatched detections dan unmatched trackers
        unmatched_detections = []
        for d in range(len(detections)):
            if d not in matched_indices[:, 0]:
                unmatched_detections.append(d)
        
        unmatched_trackers = []
        for t in range(len(self.trackers)):
            if t not in matched_indices[:, 1]:
                unmatched_trackers.append(t)
        
        # Filter matches yang IoU-nya terlalu rendah
        matches = []
        for m in matched_indices:
            if iou_matrix[m[0], m[1]] < self.iou_threshold:
                unmatched_detections.append(m[0])
                unmatched_trackers.append(m[1])
            else:
                matches.append(m)
        
        if len(matches) == 0:
            matches = np.empty((0, 2), dtype=int)
        else:
            matches = np.array(matches)
        
        return (
            matches,
            np.array(unmatched_detections, dtype=int),
            np.array(unmatched_trackers, dtype=int)
        )

    def get_position_history(self, track_id):
        """
        Ambil position history untuk track_id tertentu.
        
        :param track_id: ID track (yang sudah +1 dari internal)
        :return: List of (cx, cy) atau [] jika tidak ditemukan
        """
        for trk in self.trackers:
            if trk.id + 1 == track_id:
                return trk.position_history
        return []

    def reset(self):
        """Reset semua tracker (digunakan saat video di-loop ulang)."""
        self.trackers = []
        KalmanBoxTracker.count = 0
