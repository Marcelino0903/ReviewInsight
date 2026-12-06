
import pandas as pd


# SIMPAN RIWAYAT PREDIKSI
def save_prediction_history(file_name, result_df, user_id):
    return None


# AMBIL RIWAYAT PENGGUNA
def get_prediction_history(user_id):
    return pd.DataFrame(columns=[
        "id",
        "file_name",
        "prediction_date",
        "total_ulasan",
        "positif",
        "negatif",
        "csv_path"
    ])


# AMBIL DETAIL RIWAYAT
def get_prediction_details(history_id, user_id):
    return None


# HAPUS RIWAYAT PENGGUNA
def delete_prediction_history(history_id, user_id):
    return False
