
import os
import uuid
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text, URL

# KONFIGURASI DATABASE
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATABASE_URL = URL.create(
    "postgresql+psycopg2",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", "5432")),
    database=os.getenv("DB_NAME", "analisis_sentimen")
)

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
HISTORY_DIR = BASE_DIR / "history"
HISTORY_DIR.mkdir(parents=True, exist_ok=True)


# SIMPAN RIWAYAT PREDIKSI
def save_prediction_history(file_name, result_df, user_id):
    if result_df is None or result_df.empty:
        raise ValueError("Data hasil prediksi kosong.")
    if "sentiment" not in result_df.columns:
        raise ValueError("Kolom sentiment tidak ditemukan.")
    if user_id is None:
        raise ValueError("Pengguna belum login.")

    labels = result_df["sentiment"].astype(str).str.strip().str.lower()
    positif = int(labels.isin(["positif", "positive", "1"]).sum())
    negatif = int(labels.isin(["negatif", "negative", "0"]).sum())

    csv_path = HISTORY_DIR / f"prediction_{uuid.uuid4().hex}.csv"
    result_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    try:
        with engine.begin() as conn:
            history_id = conn.execute(text("""
                INSERT INTO prediction_history
                (user_id, file_name, prediction_date, total_ulasan, positif, negatif, csv_path)
                VALUES (:user_id, :file_name, CURRENT_TIMESTAMP, :total, :positif, :negatif, :csv_path)
                RETURNING id
            """), {
                "user_id": user_id,
                "file_name": file_name,
                "total": len(result_df),
                "positif": positif,
                "negatif": negatif,
                "csv_path": str(csv_path)
            }).scalar_one()
        return history_id
    except Exception:
        if csv_path.exists():
            csv_path.unlink()
        raise


# AMBIL RIWAYAT PENGGUNA
def get_prediction_history(user_id):
    query = text("""
        SELECT id, file_name, prediction_date, total_ulasan,
               positif, negatif, csv_path
        FROM prediction_history
        WHERE user_id = :user_id
        ORDER BY prediction_date DESC, id DESC
    """)
    with engine.connect() as conn:
        return pd.read_sql(query, conn, params={"user_id": user_id})


# AMBIL DETAIL RIWAYAT
def get_prediction_details(history_id, user_id):
    with engine.connect() as conn:
        result = conn.execute(text("""
            SELECT csv_path FROM prediction_history
            WHERE id = :history_id AND user_id = :user_id
        """), {"history_id": history_id, "user_id": user_id}).fetchone()

    if result is None or not result.csv_path:
        return None

    csv_path = Path(result.csv_path).resolve()
    if csv_path.parent != HISTORY_DIR.resolve():
        raise ValueError("Lokasi file riwayat tidak valid.")
    return pd.read_csv(csv_path) if csv_path.exists() else None


# HAPUS RIWAYAT PENGGUNA
def delete_prediction_history(history_id, user_id):
    with engine.begin() as conn:
        result = conn.execute(text("""
            SELECT csv_path FROM prediction_history
            WHERE id = :history_id AND user_id = :user_id
        """), {"history_id": history_id, "user_id": user_id}).fetchone()

        if result is None:
            return False

        conn.execute(text("""
            DELETE FROM prediction_history
            WHERE id = :history_id AND user_id = :user_id
        """), {"history_id": history_id, "user_id": user_id})

        remaining = conn.execute(
            text("SELECT COUNT(*) FROM prediction_history")
        ).scalar_one()

        if remaining == 0:
            conn.execute(text("""
                SELECT setval(
                    pg_get_serial_sequence('prediction_history', 'id'),
                    1, false
                )
            """))

    if result.csv_path:
        csv_path = Path(result.csv_path).resolve()
        if csv_path.parent == HISTORY_DIR.resolve() and csv_path.exists():
            csv_path.unlink()

    return True
