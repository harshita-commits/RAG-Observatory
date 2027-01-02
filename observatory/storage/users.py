"""Team members, their browser sessions and their API keys."""

import hashlib
import hmac
import secrets
import uuid

from ..errors import ConflictError, NotFoundError

SESSION_DAYS = 7
MIN_PASSWORD_LENGTH = 12


def _hash_password(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=5)


def _hash_token(token):
    # Tokens are random, so a fast hash is enough to keep them unreadable in the database.
    return hashlib.sha256(token.encode()).hexdigest()


class Users:
    def __init__(self, database):
        self.connect = database.connect

    def create(self, email, password):
        """Create a new user without changing an existing account."""
        email = email.strip().lower()
        if email.count("@") != 1 or any(c.isspace() for c in email) or not all(email.split("@")):
            raise ValueError("Enter a valid email address")
        if len(password) < MIN_PASSWORD_LENGTH:
            raise ValueError(f"Use a password of at least {MIN_PASSWORD_LENGTH} characters")
        salt = secrets.token_bytes(16)
        with self.connect() as db:
            user = db.execute(
                "INSERT INTO users (id, email, salt, password_hash) VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (email) DO NOTHING RETURNING id",
                (uuid.uuid4().hex, email, salt, _hash_password(password, salt)),
            ).fetchone()
            if not user:
                raise ConflictError("An account with this email already exists")

    def set_password(self, email, password):
        """Create a user or reset their password, which signs them out everywhere."""
        email = email.strip().lower()
        if "@" not in email:
            raise ValueError("Enter a valid email address")
        if len(password) < MIN_PASSWORD_LENGTH:
            raise ValueError(f"Use a password of at least {MIN_PASSWORD_LENGTH} characters")
        salt = secrets.token_bytes(16)
        with self.connect() as db:
            user = db.execute(
                "INSERT INTO users (id, email, salt, password_hash) VALUES (%s, %s, %s, %s) ON CONFLICT (email) DO UPDATE "
                "SET salt = EXCLUDED.salt, password_hash = EXCLUDED.password_hash RETURNING id",
                (uuid.uuid4().hex, email, salt, _hash_password(password, salt)),
            ).fetchone()
            db.execute("DELETE FROM tokens WHERE user_id = %s AND expires_at IS NOT NULL", (user["id"],))

    def set_admin(self, email, admin):
        with self.connect() as db:
            updated = db.execute("UPDATE users SET admin = %s WHERE email = %s", (admin, email.strip().lower()))
            if not updated.rowcount:
                raise NotFoundError("User not found")

    def remove(self, email):
        with self.connect() as db:
            if not db.execute("DELETE FROM users WHERE email = %s", (email.strip().lower(),)).rowcount:
                raise NotFoundError("User not found")

    def _add_token(self, db, user_id, name=None, days=None):
        token, identifier = secrets.token_urlsafe(32), uuid.uuid4().hex
        db.execute(
            "INSERT INTO tokens (id, hash, user_id, name, expires_at) "
            "VALUES (%s, %s, %s, %s, now() + make_interval(days => %s))",
            (identifier, _hash_token(token), user_id, name, days),
        )
        return identifier, token

    def sign_in(self, email, password):
        """Return a session token, or None when the email or password is wrong."""
        with self.connect() as db:
            user = db.execute("SELECT * FROM users WHERE email = %s", (email.strip().lower(),)).fetchone()
            # Hash even for unknown emails so response time does not reveal who has an account.
            actual = _hash_password(password, user["salt"] if user else b"unknown")
            if not user or not hmac.compare_digest(actual, user["password_hash"]):
                return None
            db.execute("DELETE FROM tokens WHERE expires_at < now()")
            return self._add_token(db, user["id"], days=SESSION_DAYS)[1]

    def sign_out(self, token):
        with self.connect() as db:
            db.execute("DELETE FROM tokens WHERE hash = %s AND expires_at IS NOT NULL", (_hash_token(token),))

    def authenticate(self, token):
        with self.connect() as db:
            return db.execute(
                "SELECT users.id, users.email, users.admin FROM tokens JOIN users ON users.id = tokens.user_id "
                "WHERE tokens.hash = %s AND (tokens.expires_at IS NULL OR tokens.expires_at > now())",
                (_hash_token(token),),
            ).fetchone()

    def create_key(self, user_id, name):
        """Return the key itself once; only its hash is stored."""
        with self.connect() as db:
            identifier, token = self._add_token(db, user_id, name=name)
        return {"id": identifier, "name": name, "key": token}

    def keys(self, user_id):
        with self.connect() as db:
            return db.execute(
                "SELECT id, name, created_at FROM tokens WHERE user_id = %s AND name IS NOT NULL ORDER BY created_at",
                (user_id,),
            ).fetchall()

    def delete_key(self, user_id, key_id):
        with self.connect() as db:
            deleted = db.execute(
                "DELETE FROM tokens WHERE id = %s AND user_id = %s AND name IS NOT NULL", (key_id, user_id)
            )
            if not deleted.rowcount:
                raise NotFoundError("API key not found")
