"""SupportDesk AI - Password hashing (Argon2) and JWT authentication.

How a protected request is checked:
    Authorization: Bearer <token>
        -> oauth2_scheme reads the token (401 if missing)
        -> decode_access_token checks signature, expiry and subject (401 if invalid)
        -> the user is loaded from the database (401 if deleted or inactive)
        -> the endpoint receives a trusted User object

The user's identity ALWAYS comes from this token, never from the request body or
from arguments written by the LLM.
"""

from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import config
from app.database import get_db
from app.models import User

# 1. Argon2id password hashing (memory-hard; the recommended modern algorithm)
password_hasher = PasswordHasher()

# A real hash of a random string, used to keep login timing the same for unknown emails
_DUMMY_HASH = password_hasher.hash("dummy-password-for-timing")

# 2. Swagger UI's "Authorize" button sends the email/password form to this URL
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

CREDENTIALS_ERROR = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Could not validate credentials. Please log in again.",
    headers={"WWW-Authenticate": "Bearer"},
)


def normalize_email(email):
    """Compare emails case-insensitively: Alice@Example.com == alice@example.com."""
    return email.strip().lower()


def hash_password(password):
    """3. Turn a plain password into an Argon2 hash (includes a random salt)."""
    return password_hasher.hash(password)


def verify_password(password, hashed_password):
    """4. Check a plain password against a stored hash. Never raises: returns True/False."""
    try:
        return password_hasher.verify(hashed_password, password)
    except (VerificationError, InvalidHashError):
        return False


def authenticate_user(db: Session, email, password):
    """5. Return the user if the email and password are correct, otherwise None.

    For an unknown email we still verify against a dummy hash, so an attacker cannot
    tell from the response time whether an email is registered.
    """
    user = db.scalars(select(User).where(User.email == normalize_email(email))).first()
    if user is None:
        verify_password(password, _DUMMY_HASH)
        return None
    if not verify_password(password, user.hashed_password) or not user.is_active:
        return None
    return user


def create_access_token(user_id, expires_delta=None):
    """6. Create a signed JWT access token for a user ID. Returns (token, seconds_valid)."""
    expires_delta = expires_delta or timedelta(minutes=config.ACCESS_TOKEN_EXPIRE_MINUTES)
    now = datetime.now(timezone.utc)
    payload = {"sub": str(user_id), "type": "access", "iat": now, "exp": now + expires_delta}
    token = jwt.encode(payload, config.require_jwt_secret(), algorithm=config.JWT_ALGORITHM)
    return token, int(expires_delta.total_seconds())


def decode_access_token(token):
    """7. Validate a token and return the user ID inside it, or raise CREDENTIALS_ERROR.

    jwt.decode checks the signature and the expiry time ("exp"). Only our algorithm
    is accepted, so a token signed with "none" or another algorithm is rejected.
    """
    try:
        payload = jwt.decode(
            token,
            config.require_jwt_secret(),
            algorithms=[config.JWT_ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Your session has expired. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except jwt.InvalidTokenError:
        raise CREDENTIALS_ERROR
    if payload.get("type") != "access" or not str(payload["sub"]).isdigit():
        raise CREDENTIALS_ERROR
    return int(payload["sub"])


def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    """8. FastAPI dependency for protected endpoints: return the logged-in, active user."""
    user_id = decode_access_token(token)
    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise CREDENTIALS_ERROR
    return user
