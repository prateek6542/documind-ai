
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from pwdlib import PasswordHash
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import (
    ACCESS_TOKEN_EXPIRE_MINUTES,
    JWT_ALGORITHM,
    JWT_SECRET_KEY,
)
from app.database import get_db
from app.models import User


# Password hashing using Argon2.
password_hash = PasswordHash.recommended()


# OAuth2 bearer-token extraction.
# The login endpoint will be implemented in app/main.py.
oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/auth/login",
)


def validate_auth_configuration() -> None:
    """Ensure JWT configuration is safe before issuing tokens."""

    if not JWT_SECRET_KEY or len(JWT_SECRET_KEY) < 32:
        raise RuntimeError(
            "JWT_SECRET_KEY must contain at least 32 characters. "
            "Configure it in your .env file."
        )

    if JWT_ALGORITHM != "HS256":
        raise RuntimeError(
            "Unsupported JWT algorithm. This application uses HS256."
        )

    if ACCESS_TOKEN_EXPIRE_MINUTES <= 0:
        raise RuntimeError(
            "ACCESS_TOKEN_EXPIRE_MINUTES must be greater than zero."
        )


def hash_password(password: str) -> str:
    """Return an Argon2 password hash."""

    if not isinstance(password, str) or not password.strip():
        raise ValueError("Password cannot be empty.")

    if len(password) > 128:
        raise ValueError("Password must not exceed 128 characters.")

    return password_hash.hash(password)


def verify_password(
    plain_password: str,
    hashed_password: str,
) -> bool:
    """Verify a plaintext password against its stored hash."""

    if not isinstance(plain_password, str):
        return False

    if not isinstance(hashed_password, str):
        return False

    try:
        return password_hash.verify(
            plain_password,
            hashed_password,
        )
    except (ValueError, TypeError):
        return False


def create_access_token(
    user_id: str,
    expires_delta: timedelta | None = None,
) -> str:
    """Create a signed JWT access token for an authenticated user."""

    validate_auth_configuration()

    if not user_id:
        raise ValueError("A valid user ID is required.")

    now = datetime.now(timezone.utc)

    expires_at = now + (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )

    if expires_at <= now:
        raise ValueError("Token expiration must be in the future.")

    payload = {
        "sub": user_id,
        "iat": now,
        "exp": expires_at,
        "token_type": "access",
    }

    return jwt.encode(
        payload,
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )


def decode_access_token(token: str) -> dict[str, Any]:
    """Validate and decode a JWT access token."""

    validate_auth_configuration()

    try:
        payload = jwt.decode(
            token,
            JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM],
            options={
                "require": [
                    "sub",
                    "iat",
                    "exp",
                    "token_type",
                ],
            },
        )

        if payload.get("token_type") != "access":
            raise jwt.InvalidTokenError("Invalid token type.")

        if not isinstance(payload.get("sub"), str):
            raise jwt.InvalidTokenError("Invalid token subject.")

        if not payload["sub"]:
            raise jwt.InvalidTokenError("Empty token subject.")

        return payload

    except jwt.InvalidTokenError as error:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from error


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    db: Annotated[Session, Depends(get_db)],
) -> User:
    """
    Resolve the authenticated user from a JWT access token.

    Rejects invalid tokens, missing users and inactive accounts.
    """

    payload = decode_access_token(token)

    user_id = payload["sub"]

    statement = select(User).where(
        User.user_id == user_id,
    )

    user = db.scalar(statement)

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive.",
        )

    return user
