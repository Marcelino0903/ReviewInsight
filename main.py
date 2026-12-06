
import os
import json
import joblib
import altair as alt
import pandas as pd
import streamlit as st

from modules.auth import register_user, login_user
from modules.preprocessing import preprocess_texts
from modules.database import (
    save_prediction_history, get_prediction_history,
    get_prediction_details, delete_prediction_history
)

# KONFIGURASI
st.set_page_config(page_title="ReviewInsight", page_icon="📊", layout="wide")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

st.markdown("""
<style>
section[data-testid="stSidebar"] {min-width:300px;max-width:300px;}
section[data-testid="stSidebar"] h1 {font-size:26px;}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:8px 0;}
section[data-testid="stSidebar"] [data-testid="stRadio"] label p {font-size:18px!important;}
section[data-testid="stSidebar"] [data-testid="stRadio"] {gap:12px;}
</style>
""", unsafe_allow_html=True)

# SESSION STATE
st.session_state.setdefault("user", None)
st.session_state.setdefault("auth_tab", "Login")

# LOGIN DAN REGISTER
def show_auth():
    st.markdown("""
    <style>
    .st-key-auth_card {background-color:#f8f9fa;border-radius:12px;padding:1.5rem;}
    .st-key-auth_card [data-testid="stBaseButton-primaryFormSubmit"] {
        background-color:#1668f3;border-color:#1668f3;color:white;font-weight:600;
    }
    .st-key-auth_card [data-testid="stBaseButton-primaryFormSubmit"]:hover {
        background-color:#1256cc;border-color:#1256cc;
    }
    .st-key-auth_card [data-testid="stBaseButton-tertiary"] {color:#6b7280;}
    </style>
    """, unsafe_allow_html=True)

    _, center, _ = st.columns([1.2, 1.2, 1.2])

    with center, st.container(border=True, key="auth_card"):
        st.header("ReviewInsight", anchor=False, text_alignment="center")
        st.caption("Sentiment Analysis System", text_alignment="center")
        st.divider()

        if st.session_state.get("auth_success"):
            st.success(st.session_state.pop("auth_success"))

        if st.session_state.auth_tab == "Login":
            st.subheader("Login", anchor=False)

            with st.form("login_form", border=False):
                username = st.text_input("Username atau Email", placeholder="Masukkan username atau email")
                password = st.text_input("Password", type="password", placeholder="Masukkan password")
                submit = st.form_submit_button("Login", type="primary", use_container_width=True)

            if submit:
                if not username.strip() or not password:
                    st.error("Semua kolom wajib diisi.")
                else:
                    user = login_user(username.strip(), password)
                    if user:
                        st.session_state.user = user
                        for key in ["result_df", "history_id", "history_result_df",
                                    "opened_history_id", "confirm_delete", "selected_history_id"]:
                            st.session_state.pop(key, None)
                        st.rerun()
                    else:
                        st.error("Username/email atau password salah.")

            if st.button("Belum punya akun? **Register**", type="tertiary", use_container_width=True):
                st.session_state.auth_tab = "Register"
                st.rerun()

        else:
            st.subheader("Register", anchor=False)

            with st.form("register_form", border=False):
                nama = st.text_input("Nama Lengkap", placeholder="Masukkan nama lengkap")
                email = st.text_input("Email", placeholder="Masukkan email")
                username = st.text_input("Username", placeholder="Masukkan username")
                password = st.text_input("Password", type="password", placeholder="Masukkan password")
                confirm = st.text_input("Konfirmasi Password", type="password", placeholder="Konfirmasi password")
                submit = st.form_submit_button("Daftar Akun", type="primary", use_container_width=True)

            if submit:
                if not all([nama.strip(), email.strip(), username.strip(), password, confirm]):
                    st.error("Semua kolom wajib diisi.")
                elif password != confirm:
                    st.error("Konfirmasi password tidak cocok.")
                elif len(password) < 8:
                    st.error("Password minimal 8 karakter.")
                elif "@" not in email or "." not in email:
                    st.error("Format email tidak valid.")
                else:
                    success, message = register_user(
                        nama.strip(), email.strip().lower(), username.strip(), password
                    )
                    if success:
                        st.session_state.auth_tab = "Login"
                        st.session_state.auth_success = message
                        st.rerun()
                    else:
                        st.error(message)

            if st.button("Sudah punya akun? **Login**", type="tertiary", use_container_width=True):
                st.session_state.auth_tab = "Login"
                st.rerun()

# CEK LOGIN
if st.session_state.user is None:
    show_auth()
    st.stop()

user = st.session_state.user
user_id = int(user["id"])

# LOAD MODEL
@st.cache_resource
def load_model():
    return tuple(joblib.load(os.path.join(MODEL_DIR, f))
                 for f in ["model.pkl", "vectorizer.pkl", "model_name.pkl"])

@st.cache_data
def load_report():
    with open(os.path.join(MODEL_DIR, "training_report.json"), encoding="utf-8") as f:
        return json.load(f)

try:
    model, vectorizer, model_name = load_model()
    report = load_report()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# FUNGSI BANTUAN
def calculate_sentiment(df):
    labels = df["sentiment"].astype(str).str.strip().str.lower()
    positif = labels.isin(["positif", "positive", "1"]).sum()
    negatif = labels.isin(["negatif", "negative", "0"]).sum()
    return int(positif), int(negatif)

def format_date(value):
    if pd.isna(value):
        return "-"
    date = pd.to_datetime(value)
    date = date.tz_localize("Asia/Jakarta") if date.tzinfo is None else date.tz_convert("Asia/Jakarta")
    bulan = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    return f"{date.day} {bulan[date.month - 1]} ({date:%H.%M} WIB)"

# DASHBOARD HASIL PREDIKSI
def show_dashboard(df):
    total = len(df)
    if total == 0:
        st.warning("Tidak ada data prediksi.")
        return

    positif, negatif = calculate_sentiment(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Ulasan", f"{total:,}")
    c2.metric("Positif", f"{positif:,}")
    c3.metric("Negatif", f"{negatif:,}")

    st.subheader("Persentase Sentimen")
    chart = pd.DataFrame({
        "Sentimen": ["Positif", "Negatif"],
        "Jumlah": [positif, negatif],
        "Persentase": [f"{positif / total * 100:.2f}%", f"{negatif / total * 100:.2f}%"]
    })
    chart = chart[chart["Jumlah"] > 0]

    pie = alt.Chart(chart).encode(
        theta=alt.Theta("Jumlah:Q", stack=True),
        color=alt.Color(
            "Sentimen:N",
            scale=alt.Scale(domain=["Positif", "Negatif"], range=["#1668f3", "#ef4444"]),
            legend=alt.Legend(orient="bottom", title=None)
        )
    )
    diagram = (
        pie.mark_arc(outerRadius=110, tooltip=None)
        + pie.mark_text(radius=70, fill="white", fontWeight="bold", tooltip=None)
        .encode(text="Persentase:N")
    ).properties(height=300)

    st.altair_chart(diagram, use_container_width=True)
    st.divider()
    st.subheader("Preview Hasil Prediksi")
    st.caption(f"Menampilkan maksimal 5 dari {total:,} ulasan.")
    st.dataframe(df.head(5), use_container_width=True, hide_index=True)

    st.download_button(
        "Download Seluruh Hasil Prediksi CSV",
        df.to_csv(index=False).encode("utf-8-sig"),
        "hasil_prediksi_sentimen.csv", "text/csv",
        key=f"download_{id(df)}"
    )

# SIDEBAR
st.sidebar.title("ReviewInsight")
st.sidebar.caption("Sentiment Analysis System")
st.sidebar.divider()
st.sidebar.write(f"👤 **{user['nama']}**")
st.sidebar.caption(f"Username: {user['username']}")

if st.sidebar.button("Logout", type="primary", use_container_width=True):
    st.session_state.clear()
    st.rerun()

st.sidebar.divider()
menu = st.sidebar.radio("Menu", ["Prediksi Sentimen", "Riwayat Prediksi"])

# HALAMAN PREDIKSI
if menu == "Prediksi Sentimen":
    st.title("ReviewInsight")
    st.write("Sistem Analisis Sentimen Ulasan Shopee")
    st.divider()
    st.subheader("Informasi Dataset")

    prep = report["preprocessing"]
    deleted = prep["total_awal"] - prep["total_akhir"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Data Awal", f"{prep['total_awal']:,}")
    c2.metric("Data Dihapus", f"{deleted:,}")
    c3.metric("Data Akhir", f"{prep['total_akhir']:,}")

    st.divider()
    st.subheader("Hasil Training Model")
    evaluation = pd.DataFrame([
        {"Algoritma": name, "Accuracy": f"{metrics['accuracy'] * 100:.2f}%"}
        for name, metrics in report["evaluation"].items()
    ])
    st.dataframe(evaluation, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Prediksi Sentimen")
    st.write("Upload dataset untuk melakukan prediksi sentimen.")
    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"], label_visibility="collapsed")

    if st.button("Proses Prediksi", type="primary", use_container_width=True):
        if uploaded_file is None:
            st.warning("Silakan upload file CSV terlebih dahulu.")
        else:
            try:
                df = pd.read_csv(uploaded_file)
                if "ulasan" not in df.columns:
                    st.error("Dataset harus memiliki kolom bernama 'ulasan'.")
                else:
                    df = df.dropna(subset=["ulasan"]).copy()
                    df["ulasan"] = df["ulasan"].astype(str)

                    with st.spinner("Melakukan preprocessing dan prediksi..."):
                        df["cleaned_text"] = preprocess_texts(df["ulasan"].tolist())
                        df = df[df["cleaned_text"].str.strip() != ""].copy()

                        if df.empty:
                            st.error("Tidak ada ulasan yang tersisa setelah preprocessing.")
                        else:
                            X = vectorizer.transform(df["cleaned_text"])
                            df["sentiment"] = model.predict(X)
                            st.session_state.result_df = df
                            st.session_state.history_id = save_prediction_history(
                                uploaded_file.name, df, user_id
                            )
                            st.success("Prediksi sentimen berhasil disimpan!")
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")

    if "result_df" in st.session_state:
        st.divider()
        show_dashboard(st.session_state.result_df)

# HALAMAN RIWAYAT PREDIKSI
elif menu == "Riwayat Prediksi":
    st.title("Riwayat Prediksi")
    st.write("Lihat kembali hasil analisis sentimen yang pernah dilakukan.")

    try:
        history_df = get_prediction_history(user_id)

        if history_df is None or history_df.empty:
            st.info("Belum ada riwayat prediksi.")
        else:
            history_df = history_df.sort_values(
                ["prediction_date", "id"], ascending=[False, False]
            ).head(5).reset_index(drop=True)

            history_df["display_id"] = range(1, len(history_df) + 1)
            id_map = dict(zip(history_df["id"].astype(int), history_df["display_id"]))

            display = history_df.copy()
            display["prediction_date"] = display["prediction_date"].apply(format_date)
            display = display.rename(columns={
                "display_id": "ID",
                "file_name": "Nama File",
                "prediction_date": "Tanggal Prediksi"
            })

            st.subheader("5 Riwayat Terbaru")
            st.dataframe(
                display[["ID", "Nama File", "Tanggal Prediksi"]],
                use_container_width=True, hide_index=True
            )

            st.divider()
            st.subheader("Buka Hasil Prediksi")
            selected_id = st.selectbox(
                "Pilih riwayat yang ingin dibuka",
                history_df["id"].tolist(),
                format_func=lambda x: (
                    f"ID {id_map[int(x)]} - "
                    f"{history_df.loc[history_df['id'] == x, 'file_name'].iloc[0]}"
                ),
                key="selected_history_id"
            )
            selected_display_id = id_map[int(selected_id)]

            if st.session_state.get("opened_history_id") != selected_id:
                st.session_state.pop("history_result_df", None)
                st.session_state.pop("opened_history_id", None)

            c1, c2 = st.columns(2)
            with c1:
                if st.button("Buka Dashboard", type="primary", use_container_width=True):
                    details = get_prediction_details(int(selected_id), user_id)
                    if details is not None and not details.empty:
                        st.session_state.history_result_df = details
                        st.session_state.opened_history_id = selected_id
                        st.rerun()
                    else:
                        st.error("Detail prediksi tidak ditemukan.")

            with c2:
                if st.button("Hapus Riwayat", use_container_width=True):
                    st.session_state.confirm_delete = selected_id
                    st.rerun()

            # KONFIRMASI HAPUS
            if st.session_state.get("confirm_delete") == selected_id:
                st.warning("Apakah kamu yakin ingin menghapus riwayat dan file CSV terkait?")
                c1, c2 = st.columns(2)

                with c1:
                    if st.button("Ya, Hapus", type="primary"):
                        if delete_prediction_history(int(selected_id), user_id):
                            for key in ["history_result_df", "opened_history_id",
                                        "confirm_delete", "selected_history_id"]:
                                st.session_state.pop(key, None)
                            st.success("Riwayat berhasil dihapus.")
                            st.rerun()
                        else:
                            st.error("Riwayat tidak ditemukan.")

                with c2:
                    if st.button("Batal"):
                        st.session_state.pop("confirm_delete", None)
                        st.rerun()

            # DASHBOARD RIWAYAT
            if ("history_result_df" in st.session_state
                    and st.session_state.get("opened_history_id") == selected_id):
                st.divider()
                st.subheader(f"Dashboard Riwayat ID {selected_display_id}")
                show_dashboard(st.session_state.history_result_df)

    except Exception as e:
        st.error(f"Gagal mengambil riwayat prediksi: {e}")
