from sqlalchemy import text
from modules.database import engine
import bcrypt


def register_user(nama, email, username, password):
    try:
        with engine.begin() as conn:

            existing = conn.execute(
                text("""
                    SELECT id FROM users
                    WHERE email = :email OR username = :username
                """),
                {
                    "email": email,
                    "username": username
                }
            ).fetchone()

            if existing:
                return False, "Email atau username sudah digunakan."

            password_hash = bcrypt.hashpw(
                password.encode("utf-8"),
                bcrypt.gensalt()
            ).decode("utf-8")

            conn.execute(
                text("""
                    INSERT INTO users
                    (full_name, email, username, password_hash)
                    VALUES
                    (:full_name, :email, :username, :password_hash)
                """),
                {
                    "full_name": nama,
                    "email": email,
                    "username": username,
                    "password_hash": password_hash
                }
            )

        return True, "Registrasi berhasil. Silakan login."

    except Exception as e:
        return False, f"Registrasi gagal: {e}"


def login_user(username, password):
    try:
        with engine.connect() as conn:
            user = conn.execute(
                text("""
                    SELECT
                        id,
                        full_name AS nama,
                        username,
                        password_hash
                    FROM users
                    WHERE username = :username
                    OR email = :username
                """),
                {"username": username}
            ).mappings().fetchone()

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

    except Exception:
        return None
