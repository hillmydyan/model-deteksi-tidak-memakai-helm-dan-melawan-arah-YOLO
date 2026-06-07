import sqlite3
import os
from datetime import datetime
import pandas as pd

DB_FILE = 'violations.db'

def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS violations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            violation_type TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            image_path TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def add_violation(violation_type, image_path):
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    # Waktu lokal
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    cursor.execute('''
        INSERT INTO violations (violation_type, timestamp, image_path)
        VALUES (?, ?, ?)
    ''', (violation_type, now, image_path))
    conn.commit()
    conn.close()

def get_recent_violations(limit=10):
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    # Ambil SEMUA jenis pelanggaran (no_helmet + wrong_way)
    cursor.execute('''
        SELECT * FROM violations
        ORDER BY timestamp DESC
        LIMIT ?
    ''', (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(ix) for ix in rows]

def get_monthly_stats():
    conn = sqlite3.connect(DB_FILE)
    # Gunakan pandas untuk mempermudah agregasi
    query = "SELECT violation_type, timestamp FROM violations"
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    if df.empty:
        return {'labels': [], 'no_helmet': [], 'wrong_way': []}
        
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    # Ambil bulan-tahun
    df['month'] = df['timestamp'].dt.strftime('%Y-%m')
    
    # Agregasi
    stats = df.groupby(['month', 'violation_type']).size().unstack(fill_value=0).reset_index()
    
    labels = stats['month'].tolist()
    no_helmet = stats.get('no_helmet', pd.Series([0]*len(labels))).tolist()
    wrong_way = stats.get('wrong_way', pd.Series([0]*len(labels))).tolist()
    
    return {
        'labels': labels,
        'no_helmet': no_helmet,
        'wrong_way': wrong_way
    }

if __name__ == '__main__':
    init_db()
    print("Database initialized.")
