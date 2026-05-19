import base64
import hashlib
import hmac
import json
import os
from datetime import datetime
from datetime import timedelta
from datetime import timezone

import jwt


USERS_PATH = "users.json"
JWT_SECRET = os.getenv("JWT_SECRET", "change-this-secret-in-production")
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_HOURS = 24


def load_users():

    if not os.path.exists(USERS_PATH):

        return {}

    with open(USERS_PATH, "r", encoding="utf-8") as file:

        return json.load(file)


def save_users(users):

    with open(USERS_PATH, "w", encoding="utf-8") as file:

        json.dump(
            users,
            file,
            ensure_ascii=False,
            indent=2
        )


def hash_password(password, salt=None):

    if salt is None:

        salt = os.urandom(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        100000
    )

    return {
        "salt": base64.b64encode(salt).decode("utf-8"),
        "hash": base64.b64encode(password_hash).decode("utf-8")
    }


def verify_password(password, user):

    salt = base64.b64decode(user["salt"])
    expected_hash = base64.b64decode(user["password_hash"])

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        100000
    )

    return hmac.compare_digest(
        password_hash,
        expected_hash
    )


def create_user(username, password):

    username = username.strip().lower()

    if not username:

        return {
            "ok": False,
            "message": "Username is required."
        }

    if len(password) < 6:

        return {
            "ok": False,
            "message": "Password must be at least 6 characters."
        }

    users = load_users()

    if username in users:

        return {
            "ok": False,
            "message": "User already exists."
        }

    password_data = hash_password(password)

    users[username] = {
        "username": username,
        "password_hash": password_data["hash"],
        "salt": password_data["salt"],
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    save_users(users)

    return {
        "ok": True,
        "message": "Signup successful."
    }


def authenticate_user(username, password):

    username = username.strip().lower()
    users = load_users()
    user = users.get(username)

    if not user:

        return None

    if not verify_password(password, user):

        return None

    return {
        "username": username
    }


def create_token(username):

    now = datetime.now(timezone.utc)

    payload = {
        "sub": username,
        "iat": now,
        "exp": now + timedelta(hours=JWT_EXPIRY_HOURS)
    }

    return jwt.encode(
        payload,
        JWT_SECRET,
        algorithm=JWT_ALGORITHM
    )


def verify_token(token):

    try:

        payload = jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM]
        )

        return {
            "username": payload["sub"]
        }

    except jwt.PyJWTError:

        return None
