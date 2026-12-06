
import streamlit as st
import bcrypt


def register_user(nama, email, username, password):
    if "temporary_users" not in st.session_state:
        st.session_state.temporary_users = {}

    users = st.session_state.temporary_users

    if username in users or any(
        user["email"] == email for user in users.values()
    ):
        return False, "Email atau username sudah digunakan."

    password_hash = bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt()
    ).decode("utf-8")

    users[username] = {
        "id": len(users) + 1,
        "nama": nama,
        "email": email,
        "username": username,
        "password_hash": password_hash
    }

    return True, "Registrasi berhasil. Silakan login."


def login_user(username, password):
    users = st.session_state.get("temporary_users", {})

    user = next(
        (
            user for user in users.values()
            if user["username"] == username
            or user["email"] == username
        ),
        None
    )

    if not user:
        return None

    valid = bcrypt.checkpw(
        password.encode("utf-8"),
        user["password_hash"].encode("utf-8")
    )

    if valid:
        return {
            "id": user["id"],
            "nama": user["nama"],
            "username": user["username"]
        }

    return None
