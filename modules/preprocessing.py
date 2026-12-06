
import re
import pandas as pd

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory


# ==========================================
# INISIALISASI STEMMER DAN STOPWORD
# ==========================================

stemmer = StemmerFactory().create_stemmer()
stopwords = set(StopWordRemoverFactory().get_stop_words())

# Mempertahankan kata negasi
negation_words = {"tidak", "bukan", "belum", "jangan", "kurang"}
stopwords -= negation_words


# ==========================================
# PREPROCESSING SATU TEKS
# ==========================================

def preprocess_text(text):
    if pd.isna(text):
        return ""

    # 1. Cleaning Data / Text
    text = str(text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    # 2. Stopword Removal
    tokens = text.split()
    tokens = [word for word in tokens if word not in stopwords]

    # 3. Case Folding
    text = " ".join(tokens).lower()

    # 4. Tokenization
    tokens = text.split()

    # 5. Stemming
    tokens = [stemmer.stem(word) for word in tokens]

    return " ".join(tokens)


# ==========================================
# PREPROCESSING BANYAK TEKS
# ==========================================

def preprocess_texts(texts):
    return [preprocess_text(text) for text in texts]


# ==========================================
# PREPROCESSING DATASET
# ==========================================

def preprocess_dataset(df, text_column="text", label_column="sentiment"):

    df = df[[text_column, label_column]].copy()

    total_awal = len(df)

    # Cleaning Data: Menghapus Missing Values
    before = len(df)
    df = df.dropna(subset=[text_column, label_column]).copy()
    data_kosong_dihapus = before - len(df)

    # Membersihkan format data
    df[text_column] = df[text_column].astype(str)
    df[label_column] = df[label_column].astype(str).str.strip().str.lower()

    # Menghapus teks kosong
    before = len(df)
    df = df[df[text_column].str.strip() != ""].copy()
    teks_kosong_dihapus = before - len(df)

    # Menghapus data duplikat
    before = len(df)
    df = df.drop_duplicates(subset=[text_column]).copy()
    duplikat_dihapus = before - len(df)

    # Memproses seluruh teks
    df["cleaned_text"] = preprocess_texts(df[text_column])

    # Menghapus hasil preprocessing kosong
    before = len(df)
    df = df[df["cleaned_text"].str.strip() != ""].copy()
    hasil_kosong_preprocessing = before - len(df)

    df = df.reset_index(drop=True)

    # Laporan preprocessing
    report = {
        "total_awal": int(total_awal),
        "data_kosong_dihapus": int(data_kosong_dihapus),
        "teks_kosong_dihapus": int(teks_kosong_dihapus),
        "duplikat_dihapus": int(duplikat_dihapus),
        "hasil_kosong_preprocessing": int(hasil_kosong_preprocessing),
        "total_akhir": int(len(df)),
        "cleaning": "Selesai",
        "stopword_removal": "Selesai",
        "case_folding": "Selesai",
        "tokenizing": "Selesai",
        "stemming": "Selesai"
    }

    return df, report