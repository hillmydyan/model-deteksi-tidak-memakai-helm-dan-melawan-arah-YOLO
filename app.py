from flask import Flask, render_template, Response, jsonify
import detector
import database
import os

app = Flask(__name__)

# --- CONFIGURATION ---
# Set ke 0 jika ingin menggunakan WEBCAM secara default
# Set ke path file (misal: "video.mp4") jika ingin menggunakan FILE VIDEO
VIDEO_SOURCE = "test_assets/input_video.mp4" 

# Validasi sumber video
if not os.path.exists(VIDEO_SOURCE) and VIDEO_SOURCE != 0:
    print(f"Saran: File {VIDEO_SOURCE} tidak ditemukan, beralih ke WEBCAM.")
    VIDEO_SOURCE = 0

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    # Generator stream dari detector.py
    return Response(detector.generate_frame(video_source=VIDEO_SOURCE),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/stats')
def api_stats():
    """Mengambil data statistik untuk grafik Chart.js"""
    stats = database.get_monthly_stats()
    return jsonify(stats)

@app.route('/api/recent')
def api_recent():
    """Mengambil 5 log pelanggaran terbaru"""
    recent = database.get_recent_violations(limit=5)
    return jsonify(recent)

if __name__ == '__main__':
    # Inisialisasi database sebelum app jalan
    database.init_db()
    
    print("\n" + "="*50)
    print("SISTEM DETEKSI HELM BERJALAN")
    print(f"Source: {'Webcam' if VIDEO_SOURCE == 0 else VIDEO_SOURCE}")
    print("Buka: http://localhost:5000")
    print("="*50 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False) # Debug False untuk performa lebih stabil
