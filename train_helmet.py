from roboflow import Roboflow
from ultralytics import YOLO
import os
import torch

# =========================================================================
# KONFIGURASI ROBOFLOW
# =========================================================================
ROBOFLOW_API_KEY = "h9dPk2bYWBauiqi6VeOg"
WORKSPACE_NAME = "titos-workspace-efdj3"
PROJECT_NAME = "helm_detector"
VERSION_NUMBER = 6 # Diubah ke versi 6

def main():
    if ROBOFLOW_API_KEY == "GANTI_DENGAN_API_KEY_ANDA":
        print("PENTING: Silakan ganti API_KEY Anda.")
        return

    # 1. Unduh Dataset
    print("\n--- 1. Mengunduh dataset terbaru dari Roboflow ---")
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(WORKSPACE_NAME).project(PROJECT_NAME)
    version = project.version(VERSION_NUMBER)
    dataset = version.download("yolov11")

    # FIX: Pastikan data.yaml memiliki path yang benar
    import yaml
    data_yaml_path = os.path.join(dataset.location, "data.yaml")
    if os.path.exists(data_yaml_path):
        with open(data_yaml_path, 'r') as f:
            data_config = yaml.safe_load(f)
        
        # Set path dasar (opsional tapi membantu)
        # data_config['path'] = os.path.abspath(dataset.location)
        
        # Pastikan path train/val/test menunjuk ke folder yang benar di dalam dataset
        # Roboflow terkadang memberikan path '../train/images' yang salah jika data.yaml di root
        data_config['train'] = "train/images"
        
        # Gunakan 'train' sebagai fallback jika 'valid' atau 'test' tidak ada
        if os.path.exists(os.path.join(dataset.location, "valid")):
            data_config['val'] = "valid/images"
        else:
            data_config['val'] = "train/images"
            print("Peringatan: Folder 'valid' tidak ditemukan, menggunakan folder 'train' untuk validasi.")
            
        if os.path.exists(os.path.join(dataset.location, "test")):
            data_config['test'] = "test/images"
        else:
            data_config['test'] = "train/images"

        with open(data_yaml_path, 'w') as f:
            yaml.dump(data_config, f)
        print(f"--- Konfigurasi dataset telah diperbaiki di {data_yaml_path} ---")


    # 2. Persiapan Model
    print("\n--- 2. Mempersiapkan model training ---")
    # Gunakan GPU jika tersedia (sangat direkomendasikan)
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Device yang digunakan: {device}")

    # Gunakan yolo11n.pt (Nano) yang lebih cocok untuk dataset kecil dan mengurangi overfitting
    model = YOLO('yolo11n.pt')

    # 3. Mulai Training dengan Parameter Optimal
    print("\n--- 3. Memulai Training (Membutuhkan Waktu) ---")
    results = model.train(
        data=f"{dataset.location}/data.yaml",
        epochs=50,         # Ditingkatkan menjadi 50 agar model lebih matang membedakan topi & helm
        imgsz=640,          # Ukuran standar YOLO
        batch=16,           # Sesuaikan dengan RAM/VRAM Anda
        patience=20,        # Berhenti jika dalam 20 epoch tidak ada kemajuan (Early Stopping)
        name='v2_helmet_model',
        device=device,
        plots=True,         # Generate grafik hasil training
        augment=True,       # Aktifkan augmentasi otomatis
        lr0=0.01,           # Learning rate awal
        close_mosaic=10     # Matikan augmentasi mosaic di 10 epoch terakhir
    )
    
    # 4. Selesai
    print("\n" + "="*60)
    print("TRAINING SELESAI!")
    print(f"File model terbaik: {results.save_dir}/weights/best.pt")
    print("SARAN: Salin file 'best.pt' tersebut ke folder 'models/best_helmet_yolo11.pt'")
    print("="*60)

if __name__ == '__main__':
    main()
