
import os
import json
import joblib
import altair as alt
import pandas as pd
import streamlit as st

from modules.auth import register_user, login_user
from modules.preprocessing import preprocess_texts


# KONFIGURASI
st.set_page_config(
    page_title="ReviewInsight",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")


st.markdown("""
<style>
section[data-testid="stSidebar"] {
    min-width: 300px;
    max-width: 300px;
}
section[data-testid="stSidebar"] h1 {
    font-size: 26px;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 8px 0;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    font-size: 18px !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] {
    gap: 12px;
}
</style>
""", unsafe_allow_html=True)


# SESSION STATE
st.session_state.setdefault("user", None)
st.session_state.setdefault("auth_tab", "Login")


# LOGIN DAN REGISTER
def show_auth():
    st.markdown("""
    <style>
    .st-key-auth_card {
        background-color: #f8f9fa;
        border-radius: 12px;
        padding: 1.5rem;
    }
    .st-key-auth_card [data-testid="stBaseButton-primaryFormSubmit"] {
        background-color: #1668f3;
        border-color: #1668f3;
        color: white;
        font-weight: 600;
    }
    .st-key-auth_card [data-testid="stBaseButton-primaryFormSubmit"]:hover {
        background-color: #1256cc;
        border-color: #1256cc;
    }
    .st-key-auth_card [data-testid="stBaseButton-tertiary"] {
        color: #6b7280;
    }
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
                username = st.text_input(
                    "Username atau Email",
                    placeholder="Masukkan username atau email"
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Masukkan password"
                )
                submit = st.form_submit_button(
                    "Login",
                    type="primary",
                    use_container_width=True
                )

            if submit:
                if not username.strip() or not password:
                    st.error("Semua kolom wajib diisi.")
                else:
                    user = login_user(username.strip(), password)

                    if user:
                        st.session_state.user = user
                        st.session_state.pop("result_df", None)
                        st.rerun()
                    else:
                        st.error("Username/email atau password salah.")

            if st.button(
                "Belum punya akun? **Register**",
                type="tertiary",
                use_container_width=True
            ):
                st.session_state.auth_tab = "Register"
                st.rerun()

        else:
            st.subheader("Register", anchor=False)

            with st.form("register_form", border=False):
                nama = st.text_input(
                    "Nama Lengkap",
                    placeholder="Masukkan nama lengkap"
                )
                email = st.text_input(
                    "Email",
                    placeholder="Masukkan email"
                )
                username = st.text_input(
                    "Username",
                    placeholder="Masukkan username"
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Masukkan password"
                )
                confirm = st.text_input(
                    "Konfirmasi Password",
                    type="password",
                    placeholder="Konfirmasi password"
                )
                submit = st.form_submit_button(
                    "Daftar Akun",
                    type="primary",
                    use_container_width=True
                )

            if submit:
                if not all([
                    nama.strip(),
                    email.strip(),
                    username.strip(),
                    password,
                    confirm
                ]):
                    st.error("Semua kolom wajib diisi.")

                elif password != confirm:
                    st.error("Konfirmasi password tidak cocok.")

                elif len(password) < 8:
                    st.error("Password minimal 8 karakter.")

                elif "@" not in email or "." not in email:
                    st.error("Format email tidak valid.")

                else:
                    success, message = register_user(
                        nama.strip(),
                        email.strip().lower(),
                        username.strip(),
                        password
                    )

                    if success:
                        st.session_state.auth_tab = "Login"
                        st.session_state.auth_success = message
                        st.rerun()
                    else:
                        st.error(message)

            if st.button(
                "Sudah punya akun? **Login**",
                type="tertiary",
                use_container_width=True
            ):
                st.session_state.auth_tab = "Login"
                st.rerun()


# CEK LOGIN
if st.session_state.user is None:
    show_auth()
    st.stop()

user = st.session_state.user


# LOAD MODEL
@st.cache_resource
def load_model():
    return tuple(
        joblib.load(os.path.join(MODEL_DIR, file))
        for file in [
            "model.pkl",
            "vectorizer.pkl",
            "model_name.pkl"
        ]
    )


@st.cache_data
def load_report():
    with open(
        os.path.join(MODEL_DIR, "training_report.json"),
        encoding="utf-8"
    ) as f:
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
        "Persentase": [
            f"{positif / total * 100:.2f}%",
            f"{negatif / total * 100:.2f}%"
        ]
    })

    chart = chart[chart["Jumlah"] > 0]

    pie = alt.Chart(chart).encode(
        theta=alt.Theta("Jumlah:Q", stack=True),
        color=alt.Color(
            "Sentimen:N",
            scale=alt.Scale(
                domain=["Positif", "Negatif"],
                range=["#1668f3", "#ef4444"]
            ),
            legend=alt.Legend(orient="bottom", title=None)
        )
    )

    diagram = (
        pie.mark_arc(outerRadius=110, tooltip=None)
        + pie.mark_text(
            radius=70,
            fill="white",
            fontWeight="bold",
            tooltip=None
        ).encode(text="Persentase:N")
    ).properties(height=300)

    st.altair_chart(diagram, use_container_width=True)

    st.divider()
    st.subheader("Preview Hasil Prediksi")
    st.caption(f"Menampilkan maksimal 5 dari {total:,} ulasan.")

    st.dataframe(
        df.head(5),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Seluruh Hasil Prediksi CSV",
        df.to_csv(index=False).encode("utf-8-sig"),
        "hasil_prediksi_sentimen.csv",
        "text/csv",
        key="download_result"
    )


# SIDEBAR
st.sidebar.title("ReviewInsight")
st.sidebar.caption("Sentiment Analysis System")
st.sidebar.divider()

st.sidebar.write(f"👤 **{user['nama']}**")
st.sidebar.caption(f"Username: {user['username']}")

if st.sidebar.button(
    "Logout",
    type="primary",
    use_container_width=True
):
    st.session_state.clear()
    st.rerun()


# HALAMAN PREDIKSI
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
    {
        "Algoritma": name,
        "Accuracy": f"{metrics['accuracy'] * 100:.2f}%"
    }
    for name, metrics in report["evaluation"].items()
])

st.dataframe(
    evaluation,
    use_container_width=True,
    hide_index=True
)

st.divider()

st.subheader("Prediksi Sentimen")
st.write("Upload dataset untuk melakukan prediksi sentimen.")

uploaded_file = st.file_uploader(
    "Pilih file CSV",
    type=["csv"],
    label_visibility="collapsed"
)


# PROSES PREDIKSI
if st.button(
    "Proses Prediksi",
    type="primary",
    use_container_width=True
):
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
                    df["cleaned_text"] = preprocess_texts(
                        df["ulasan"].tolist()
                    )

                    df = df[
                        df["cleaned_text"].str.strip() != ""
                    ].copy()

                    if df.empty:
                        st.error(
                            "Tidak ada ulasan yang tersisa setelah preprocessing."
                        )

                    else:
                        X = vectorizer.transform(df["cleaned_text"])
                        df["sentiment"] = model.predict(X)

                        st.session_state.result_df = df

                        st.success(
                            "Prediksi sentimen berhasil dilakukan!"
                        )

        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")


# TAMPILKAN HASIL
if "result_df" in st.session_state:
    st.divider()
    show_dashboard(st.session_state.result_df)
