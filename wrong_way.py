"""
Wrong-Way Detection — Deteksi Kendaraan Lawan Arah
=====================================================
Modul untuk mendeteksi apakah pengendara bergerak melawan arah
berdasarkan history posisi dari SORT tracker.

Cara kerja:
1. Ambil history posisi pusat bounding box (dari SORT tracker)
2. Hitung vektor perpindahan rata-rata (arah gerak)
3. Bandingkan dengan arah normal lalu lintas
4. Jika berlawanan → tandai sebagai lawan arah
"""

import numpy as np


# ==========================================
# KONFIGURASI ARAH NORMAL
# ==========================================
# Arah normal: kendaraan bergerak ke KANAN (left_to_right)
# Lawan arah: kendaraan bergerak ke KIRI (right_to_left)
NORMAL_DIRECTION = "left_to_right"

# Jumlah frame minimum untuk menghitung arah (terlalu sedikit → tidak akurat)
MIN_HISTORY_FRAMES = 10

# Perpindahan minimum (pixel) agar dianggap bergerak
# Jika terlalu kecil → objek diam bisa salah terdeteksi
MIN_DISPLACEMENT = 30

# Threshold sudut (derajat) dari arah normal untuk dianggap lawan arah
# 120° = cukup toleran, 90° = sangat ketat
ANGLE_THRESHOLD = 120


def get_normal_vector(direction_string):
    """
    Konversi string arah ke vektor unit 2D.
    
    Koordinat layar:
        → x positif = ke kanan
        ↓ y positif = ke bawah
    
    :param direction_string: 'right_to_left', 'left_to_right', 
                              'top_to_bottom', 'bottom_to_top'
    :return: numpy array [vx, vy]
    """
    direction_map = {
        "right_to_left":  np.array([-1.0,  0.0]),   # ← ke kiri
        "left_to_right":  np.array([ 1.0,  0.0]),   # → ke kanan
        "top_to_bottom":  np.array([ 0.0,  1.0]),   # ↓ ke bawah
        "bottom_to_top":  np.array([ 0.0, -1.0]),   # ↑ ke atas
    }
    
    if direction_string not in direction_map:
        raise ValueError(
            f"Arah tidak valid: '{direction_string}'. "
            f"Gunakan salah satu: {list(direction_map.keys())}"
        )
    
    return direction_map[direction_string]


def get_movement_vector(position_history, min_frames=None):
    """
    Hitung vektor arah pergerakan rata-rata dari history posisi.
    
    Menggunakan metode: perpindahan total (titik pertama → titik terakhir)
    ditambah rata-rata perpindahan antar-frame untuk stabilitas.
    
    :param position_history: List of (cx, cy) posisi pusat bounding box
    :param min_frames: Override jumlah frame minimum (default: MIN_HISTORY_FRAMES)
    :return: (vector, displacement) — vektor arah unit dan jarak perpindahan total
             Mengembalikan (None, 0) jika history tidak cukup
    """
    if min_frames is None:
        min_frames = MIN_HISTORY_FRAMES
    
    if len(position_history) < min_frames:
        return None, 0.0
    
    # Ambil N frame terakhir
    recent = position_history[-min_frames:]
    
    # Metode 1: Perpindahan total (titik awal → titik akhir)
    start = np.array(recent[0])
    end = np.array(recent[-1])
    total_displacement = end - start
    
    # Hitung magnitude perpindahan
    magnitude = np.linalg.norm(total_displacement)
    
    if magnitude < 1e-6:
        return None, 0.0
    
    # Normalisasi jadi unit vector
    unit_vector = total_displacement / magnitude
    
    return unit_vector, magnitude


def is_wrong_way(position_history, normal_direction=None,
                 min_frames=None, min_displacement=None, angle_threshold=None):
    """
    Cek apakah objek bergerak melawan arah lalu lintas.
    
    :param position_history: List of (cx, cy) posisi pusat
    :param normal_direction: String arah normal (default: NORMAL_DIRECTION dari config)
    :param min_frames:       Override MIN_HISTORY_FRAMES
    :param min_displacement: Override MIN_DISPLACEMENT
    :param angle_threshold:  Override ANGLE_THRESHOLD
    
    :return: (is_wrong, confidence, direction_info)
             - is_wrong:       True jika lawan arah
             - confidence:     0.0–1.0 seberapa yakin (berdasarkan sudut)
             - direction_info: Dict dengan detail arah untuk debugging
    """
    # Gunakan default jika tidak di-override
    if normal_direction is None:
        normal_direction = NORMAL_DIRECTION
    if min_frames is None:
        min_frames = MIN_HISTORY_FRAMES
    if min_displacement is None:
        min_displacement = MIN_DISPLACEMENT
    if angle_threshold is None:
        angle_threshold = ANGLE_THRESHOLD
    
    # Default return (tidak lawan arah)
    default_result = (False, 0.0, {"status": "insufficient_data"})
    
    # Cek minimum history
    if len(position_history) < min_frames:
        return default_result
    
    # Hitung vektor pergerakan
    movement_vector, displacement = get_movement_vector(position_history, min_frames=min_frames)
    
    if movement_vector is None:
        return default_result
    
    # Cek perpindahan minimum (filter objek diam/bergerak sangat lambat)
    if displacement < min_displacement:
        return (False, 0.0, {
            "status": "stationary",
            "displacement": displacement,
            "min_required": min_displacement
        })
    
    # Ambil vektor arah normal
    normal_vector = get_normal_vector(normal_direction)
    
    # Hitung sudut antara movement vector dan normal vector
    # cos(θ) = (A · B) / (|A| × |B|)
    dot_product = np.dot(movement_vector, normal_vector)
    
    # Clamp untuk menghindari error floating point
    dot_product = np.clip(dot_product, -1.0, 1.0)
    
    # Sudut dalam derajat
    angle_deg = np.degrees(np.arccos(dot_product))
    
    # Jika sudut > threshold → lawan arah
    is_wrong = angle_deg > angle_threshold
    
    # Confidence: semakin besar sudutnya dari threshold, semakin yakin
    if is_wrong:
        # Normalize confidence: threshold → 0.0, 180° → 1.0
        confidence = min(1.0, (angle_deg - angle_threshold) / (180.0 - angle_threshold))
    else:
        confidence = 0.0
    
    direction_info = {
        "status": "wrong_way" if is_wrong else "correct_way",
        "angle_from_normal": round(angle_deg, 1),
        "displacement": round(displacement, 1),
        "movement_vector": movement_vector.tolist(),
        "normal_vector": normal_vector.tolist(),
        "threshold": angle_threshold,
    }
    
    return (is_wrong, confidence, direction_info)


def get_direction_label(position_history):
    """
    Dapatkan label arah pergerakan yang bisa dibaca manusia.
    Digunakan untuk ditampilkan di bounding box.
    
    :param position_history: List of (cx, cy)
    :return: String label arah ("→ KANAN", "← KIRI", "↓ BAWAH", "↑ ATAS", "—")
    """
    if len(position_history) < 5:
        return "—"
    
    recent = position_history[-5:]
    start = np.array(recent[0])
    end = np.array(recent[-1])
    delta = end - start
    
    # Jika hampir tidak bergerak
    if np.linalg.norm(delta) < 5:
        return "—"
    
    # Tentukan arah dominan
    if abs(delta[0]) > abs(delta[1]):
        # Horizontal dominant
        return "→ KANAN" if delta[0] > 0 else "← KIRI"
    else:
        # Vertical dominant
        return "↓ BAWAH" if delta[1] > 0 else "↑ ATAS"
