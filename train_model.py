
import json
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.ticker import PercentFormatter

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score
)

from statsmodels.stats.contingency_tables import cochrans_q
from modules.preprocessing import preprocess_dataset


# 1. KONFIGURASI
start_time = time.perf_counter()

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Dataset_Training.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

print("\n=== REVIEWINSIGHT MODEL TRAINING ===", flush=True)


# 2. MEMBACA DATASET
stage_time = time.perf_counter()

print("\n[1/8] Membaca dataset...", flush=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

if not {"text", "sentiment"}.issubset(df.columns):
    raise ValueError("Kolom text dan sentiment harus tersedia.")

total_awal = len(df)

df["sentiment"] = df["sentiment"].astype("string").str.strip().str.lower()
df = df.dropna(subset=["sentiment"])
df = df[df["sentiment"] != ""]

print(f"Data awal: {total_awal}", flush=True)
print(f"Selesai membaca dataset: {time.perf_counter() - stage_time:.2f} detik")


# 3. PREPROCESSING
stage_time = time.perf_counter()

print("\n[2/8] Memulai preprocessing...", flush=True)
print("Mohon tunggu, proses ini dapat membutuhkan waktu.", flush=True)

df, preprocessing_report = preprocess_dataset(
    df,
    text_column="text",
    label_column="sentiment"
)

if df.empty or df["sentiment"].nunique() < 2:
    raise ValueError("Dataset harus memiliki minimal dua kelas.")

if df["sentiment"].value_counts().min() < 2:
    raise ValueError("Setiap kelas harus memiliki minimal dua data.")

print(f"Data setelah preprocessing: {len(df)}", flush=True)
print(f"Preprocessing selesai: {time.perf_counter() - stage_time:.2f} detik")


# 4. SPLIT DATA
stage_time = time.perf_counter()

print("\n[3/8] Membagi data training dan testing...", flush=True)

X_train, X_test, y_train, y_test = train_test_split(
    df["cleaned_text"],
    df["sentiment"],
    test_size=0.2,
    random_state=42,
    stratify=df["sentiment"]
)

print(f"Data training: {len(y_train)}", flush=True)
print(f"Data testing: {len(y_test)}", flush=True)
print(f"Selesai: {time.perf_counter() - stage_time:.2f} detik")


# 5. TF-IDF
stage_time = time.perf_counter()

print("\n[4/8] Mengubah teks menggunakan TF-IDF...", flush=True)

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

print(f"Jumlah fitur TF-IDF: {len(vectorizer.get_feature_names_out())}", flush=True)
print(f"TF-IDF selesai: {time.perf_counter() - stage_time:.2f} detik")


# 6. TRAINING DAN EVALUASI
models = {
    "Naive Bayes": MultinomialNB(),
    "SVM": LinearSVC(random_state=42),
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    )
}

results = {}
correct_predictions = {}

best_model = None
best_name = None
best_accuracy = -1

print("\n[5/8] Memulai training dan evaluasi model...", flush=True)

for name, model in models.items():
    model_time = time.perf_counter()

    print(f"\nMelatih {name}...", flush=True)

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    correct_predictions[name] = (pred == y_test).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(
            y_test, pred, average="weighted", zero_division=0
        ),
        "recall": recall_score(
            y_test, pred, average="weighted", zero_division=0
        ),
        "f1_score": f1_score(
            y_test, pred, average="weighted", zero_division=0
        )
    }

    results[name] = {
        key: float(value) for key, value in metrics.items()
    }

    print(f"Hasil {name}:", flush=True)

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}", flush=True)

    print(
        f"Waktu training: {time.perf_counter() - model_time:.2f} detik",
        flush=True
    )

    if metrics["accuracy"] > best_accuracy:
        best_accuracy = metrics["accuracy"]
        best_model = model
        best_name = name


# 7. HYPOTHESIS TESTING
stage_time = time.perf_counter()

print("\n[6/8] Menjalankan Hypothesis Testing...", flush=True)

correct_df = pd.DataFrame(correct_predictions)

test_result = cochrans_q(correct_df.to_numpy())

chi_square = float(test_result.statistic)
p_value = float(test_result.pvalue)
alpha = 0.05

decision = (
    "H0 DITOLAK"
    if p_value < alpha
    else "H0 TIDAK DAPAT DITOLAK"
)

conclusion = (
    "Terdapat perbedaan performa yang signifikan."
    if p_value < alpha
    else "Belum terdapat bukti perbedaan performa yang signifikan."
)

print("\n=== HYPOTHESIS TESTING ===", flush=True)
print("Metode: Cochran's Q Test", flush=True)
print(f"Chi-Square: {chi_square:.4f}", flush=True)
print(f"P-Value: {p_value:.4f}", flush=True)
print(f"Signifikansi: {alpha}", flush=True)
print("H0: Tidak terdapat perbedaan performa ketiga algoritma.", flush=True)
print("H1: Terdapat perbedaan performa ketiga algoritma.", flush=True)
print(f"Keputusan: {decision}", flush=True)
print(f"Kesimpulan: {conclusion}", flush=True)

print(
    f"Waktu Hypothesis Testing: {time.perf_counter() - stage_time:.2f} detik",
    flush=True
)


# 8. GRAFIK DAN PENYIMPANAN
stage_time = time.perf_counter()

print("\n[7/8] Membuat grafik evaluasi...", flush=True)

metrics_df = pd.DataFrame(results).T

ax = metrics_df.plot(kind="bar", figsize=(10, 5))
ax.set_title("Perbandingan Evaluasi Model")
ax.set_xlabel("Algoritma")
ax.set_ylabel("Nilai Evaluasi")
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend(loc="lower right")

plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "evaluasi_model.png")
plt.close()

print("Grafik berhasil disimpan.", flush=True)

print("\n[8/8] Menyimpan model dan laporan...", flush=True)

joblib.dump(best_model, MODEL_DIR / "model.pkl")
joblib.dump(vectorizer, MODEL_DIR / "vectorizer.pkl")
joblib.dump(best_name, MODEL_DIR / "model_name.pkl")

training_report = {
    "preprocessing": preprocessing_report,
    "evaluation": results,
    "best_model": best_name,
    "selection_metric": "accuracy",
    "hypothesis_testing": {
        "method": "Cochran's Q Test",
        "chi_square": chi_square,
        "p_value": p_value,
        "significance": alpha,
        "decision": decision,
        "conclusion": conclusion
    },
    "dataset": {
        "total_awal": int(total_awal),
        "total_setelah_preprocessing": len(df),
        "data_training": len(y_train),
        "data_testing": len(y_test)
    }
}

with open(
    MODEL_DIR / "training_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(training_report, f, indent=4, ensure_ascii=False)

print("Model dan laporan berhasil disimpan.", flush=True)
print(f"Waktu penyimpanan: {time.perf_counter() - stage_time:.2f} detik", flush=True)


# 9. HASIL AKHIR
total_waktu = time.perf_counter() - start_time

print("\n=== TRAINING SELESAI ===", flush=True)
print(f"Model terbaik: {best_name}", flush=True)
print(f"Akurasi terbaik: {best_accuracy:.4f}", flush=True)
print(f"Total waktu training: {total_waktu:.2f} detik", flush=True)
print("Model dan laporan berhasil disimpan.", flush=True)
