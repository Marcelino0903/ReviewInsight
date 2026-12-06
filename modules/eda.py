
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def run_eda(df, output_dir="outputs/eda"):

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 1. Memeriksa Missing Values
    print("\n===== ANALISIS MISSING VALUES =====")

    missing = df.isnull().sum()

    missing_percent = (
        missing / len(df) * 100 if len(df) > 0
        else pd.Series(0, index=df.columns)
    )

    missing_report = pd.DataFrame({
        "Jumlah Missing": missing,
        "Persentase (%)": missing_percent
    })

    print(missing_report)

    # 2. Visualisasi Missing Values
    plt.figure(figsize=(9, 5))

    missing.plot(kind="bar")

    plt.title("Missing Values pada Dataset Ulasan Shopee")
    plt.xlabel("Kolom Dataset")
    plt.ylabel("Jumlah Data Kosong")
    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()
    plt.savefig(output_path / "missing_values.png")
    plt.show()
    plt.close()

    # 3. Menyimpan Laporan
    missing_report.to_csv(
        output_path / "laporan_missing_values.csv"
    )

    total_missing = int(missing.sum())

    print("\n===== HASIL EDA =====")
    print(f"Total data    : {len(df)}")
    print(f"Total kolom   : {len(df.columns)}")
    print(f"Total missing : {total_missing}")

    if total_missing == 0:
        print("Dataset tidak memiliki missing values.")
    else:
        print("Dataset memiliki missing values.")

    print(f"\nHasil disimpan di: {output_path}")

    return missing_report


# =====================================
# MENJALANKAN EDA LANGSUNG
# =====================================

if __name__ == "__main__":

    # Lokasi dataset
    dataset_path = Path("data/Dataset_Training.csv")

    if not dataset_path.exists():
        print(f"Dataset tidak ditemukan: {dataset_path}")
    else:
        df = pd.read_csv(dataset_path)
        run_eda(df)
