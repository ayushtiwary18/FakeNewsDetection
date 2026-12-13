"""SQLite-backed user authentication with salted PBKDF2-HMAC-SHA256 hashing
and automatic migration/upgrade for legacy SHA-256 credentials.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from src.config import DB_PATH

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
PBKDF2_ITERATIONS = 120_000


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def _get_connection(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Create the SQLite users table and index if they do not exist."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL,
                last_login_at TEXT
            )
            """
        )


def hash_password(password: str) -> str:
    """Hash a password with a fresh 16-byte random salt using PBKDF2-HMAC-SHA256."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${salt}${digest}"


def _verify_hash(password: str, stored_hash: str) -> tuple[bool, bool]:
    """Return (is_valid, needs_upgrade)."""
    if not isinstance(stored_hash, str) or not stored_hash:
        return False, False

    if stored_hash.startswith("pbkdf2_sha256$"):
        parts = stored_hash.split("$")
        if len(parts) != 3:
            return False, False
        _, salt, expected_hex = parts
        computed = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            PBKDF2_ITERATIONS,
        ).hex()
        return hmac.compare_digest(computed, expected_hex), False

    legacy_digest = hashlib.sha256(password.encode("utf-8")).hexdigest()
    return hmac.compare_digest(legacy_digest, stored_hash), True


def migrate_csv_users(csv_path: Path | str, db_path: Path | str = DB_PATH) -> int:
    """Import existing users from a legacy CSV file into SQLite without overwriting."""
    src = Path(csv_path)
    if not src.exists() or src.stat().st_size == 0:
        return 0

    init_db(db_path)
    migrated = 0
    now = _utc_now_iso()
    with src.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        with _get_connection(db_path) as conn:
            for row in reader:
                username = (row.get("username") or "").strip()
                pw_hash = (row.get("password") or "").strip()
                if not username or not pw_hash:
                    continue
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO users (username, password_hash, role, created_at)
                    VALUES (?, ?, 'user', ?)
                    """,
                    (username, pw_hash, now),
                )
                migrated += cur.rowcount
    return migrated


def register_user(
    username: str,
    password: str,
    db_path: Path | str = DB_PATH,
    role: str = "user",
) -> tuple[bool, str]:
    """Validate and insert a new user into SQLite. Returns (success, message)."""
    username = (username or "").strip()
    if not USERNAME_RE.match(username):
        return (
            False,
            "Username must be 3–32 characters using only letters, numbers, '.', '_' or '-'.",
        )
    if not password or len(password) < 6:
        return False, "Password must be at least 6 characters long."

    init_db(db_path)
    pw_hash = hash_password(password)
    now = _utc_now_iso()
    try:
        with _get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO users (username, password_hash, role, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (username, pw_hash, role, now),
            )
        return True, "Account created successfully! You can now sign in."
    except sqlite3.IntegrityError:
        return False, "Username already exists. Please choose another."


def verify_user(
    username: str,
    password: str,
    db_path: Path | str = DB_PATH,
) -> bool:
    """Verify credentials against SQLite, updating last_login_at and upgrading legacy hashes."""
    username = (username or "").strip()
    if not username or not password:
        return False

    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, password_hash FROM users WHERE username = ?",
            (username,),
        ).fetchone()
        if row is None:
            return False

        is_valid, needs_upgrade = _verify_hash(password, row["password_hash"])
        if not is_valid:
            return False

        now = _utc_now_iso()
        if needs_upgrade:
            conn.execute(
                "UPDATE users SET password_hash = ?, last_login_at = ? WHERE id = ?",
                (hash_password(password), now, row["id"]),
            )
        else:
            conn.execute(
                "UPDATE users SET last_login_at = ? WHERE id = ?",
                (now, row["id"]),
            )
        return True


def get_user_info(username: str, db_path: Path | str = DB_PATH) -> dict | None:
    """Return non-sensitive account metadata for a given username."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, role, created_at, last_login_at FROM users WHERE username = ?",
            ((username or "").strip(),),
        ).fetchone()
        return dict(row) if row is not None else None
