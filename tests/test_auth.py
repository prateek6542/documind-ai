
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app
from app.models import User


@pytest.fixture
def test_database() -> Generator[sessionmaker, None, None]:
    """Create an isolated in-memory SQLite database for each test."""

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    testing_session_local = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = testing_session_local()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    yield testing_session_local

    app.dependency_overrides.pop(get_db, None)
    engine.dispose()


@pytest.fixture
def client(test_database):
    """Provide a test client using the isolated database."""

    with TestClient(app) as test_client:
        yield test_client


# --------------------------------------------------
# Registration tests
# --------------------------------------------------

def test_register_user_successfully(client):
    response = client.post(
        "/auth/register",
        json={
            "email": "newuser@example.com",
            "password": "SecurePassword123!",
        },
    )

    assert response.status_code == 201

    result = response.json()

    assert result["email"] == "newuser@example.com"
    assert result["role"] == "user"
    assert result["is_active"] is True
    assert "user_id" in result
    assert "hashed_password" not in result


def test_register_normalizes_email(client):
    response = client.post(
        "/auth/register",
        json={
            "email": "  NEWUSER@EXAMPLE.COM  ",
            "password": "SecurePassword123!",
        },
    )

    assert response.status_code == 201
    assert response.json()["email"] == "newuser@example.com"


def test_register_rejects_duplicate_email(client):
    payload = {
        "email": "duplicate@example.com",
        "password": "SecurePassword123!",
    }

    first_response = client.post(
        "/auth/register",
        json=payload,
    )

    second_response = client.post(
        "/auth/register",
        json=payload,
    )

    assert first_response.status_code == 201
    assert second_response.status_code == 409


def test_register_rejects_short_password(client):
    response = client.post(
        "/auth/register",
        json={
            "email": "weak@example.com",
            "password": "short",
        },
    )

    assert response.status_code == 422


def test_register_does_not_allow_admin_role(client):
    response = client.post(
        "/auth/register",
        json={
            "email": "regular@example.com",
            "password": "SecurePassword123!",
            "role": "admin",
        },
    )

    assert response.status_code == 201
    assert response.json()["role"] == "user"


# --------------------------------------------------
# Login tests
# --------------------------------------------------

def test_login_successfully(client):
    client.post(
        "/auth/register",
        json={
            "email": "login@example.com",
            "password": "SecurePassword123!",
        },
    )

    response = client.post(
        "/auth/login",
        data={
            "username": "login@example.com",
            "password": "SecurePassword123!",
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["token_type"] == "bearer"
    assert isinstance(result["access_token"], str)
    assert len(result["access_token"]) > 0
    assert result["expires_in"] > 0


def test_login_rejects_incorrect_password(client):
    client.post(
        "/auth/register",
        json={
            "email": "login@example.com",
            "password": "SecurePassword123!",
        },
    )

    response = client.post(
        "/auth/login",
        data={
            "username": "login@example.com",
            "password": "WrongPassword123!",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Incorrect email or password."


def test_login_rejects_unknown_email(client):
    response = client.post(
        "/auth/login",
        data={
            "username": "unknown@example.com",
            "password": "SecurePassword123!",
        },
    )

    assert response.status_code == 401


def test_login_rejects_inactive_account(client, test_database):
    client.post(
        "/auth/register",
        json={
            "email": "inactive@example.com",
            "password": "SecurePassword123!",
        },
    )

    with test_database() as db:
        user = db.scalar(
            select(User).where(
                User.email == "inactive@example.com"
            )
        )

        assert user is not None
        user.is_active = False
        db.commit()

    response = client.post(
        "/auth/login",
        data={
            "username": "inactive@example.com",
            "password": "SecurePassword123!",
        },
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "User account is inactive."


# --------------------------------------------------
# Authenticated profile tests
# --------------------------------------------------

def test_profile_requires_authentication(client):
    response = client.get("/auth/me")

    assert response.status_code == 401


def test_profile_returns_authenticated_user(client):
    client.post(
        "/auth/register",
        json={
            "email": "profile@example.com",
            "password": "SecurePassword123!",
        },
    )

    login_response = client.post(
        "/auth/login",
        data={
            "username": "profile@example.com",
            "password": "SecurePassword123!",
        },
    )

    token = login_response.json()["access_token"]

    response = client.get(
        "/auth/me",
        headers={
            "Authorization": f"Bearer {token}",
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["email"] == "profile@example.com"
    assert result["role"] == "user"
    assert result["is_active"] is True
    assert "hashed_password" not in result


def test_profile_rejects_invalid_token(client):
    response = client.get(
        "/auth/me",
        headers={
            "Authorization": "Bearer invalid.token.value",
        },
    )

    assert response.status_code == 401


def test_profile_rejects_deactivated_user(client, test_database):
    client.post(
        "/auth/register",
        json={
            "email": "deactivated@example.com",
            "password": "SecurePassword123!",
        },
    )

    login_response = client.post(
        "/auth/login",
        data={
            "username": "deactivated@example.com",
            "password": "SecurePassword123!",
        },
    )

    token = login_response.json()["access_token"]

    with test_database() as db:
        user = db.scalar(
            select(User).where(
                User.email == "deactivated@example.com"
            )
        )

        assert user is not None
        user.is_active = False
        db.commit()

    response = client.get(
        "/auth/me",
        headers={
            "Authorization": f"Bearer {token}",
        },
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "User account is inactive."
