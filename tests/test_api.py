import pytest
from fastapi.testclient import TestClient

from vericlaim import api


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "test-only-secret-key-that-is-long-enough-123456")
    monkeypatch.setenv("JWT_ACCESS_TOKEN_MINUTES", "30")
    monkeypatch.setattr(api, "DATABASE_PATH", str(tmp_path / "test.db"))
    with TestClient(api.app) as test_client:
        yield test_client


def test_register_login_and_current_user(client):
    response = client.post(
        "/auth/register",
        json={"email": "Student@example.com", "password": "a-strong-test-password"},
    )
    assert response.status_code == 201
    token = response.json()["access_token"]
    assert response.json()["token_type"] == "bearer"

    me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "student@example.com"

    login = client.post(
        "/auth/login",
        json={"email": "student@example.com", "password": "a-strong-test-password"},
    )
    assert login.status_code == 200
    assert login.json()["access_token"]


def test_duplicate_email_is_rejected(client):
    payload = {"email": "same@example.com", "password": "a-strong-test-password"}
    assert client.post("/auth/register", json=payload).status_code == 201
    assert client.post("/auth/register", json=payload).status_code == 409


def test_protected_verify_requires_login(client):
    payload = {"claim": "Stockholm is the capital of Sweden.", "evidence": "Stockholm is the capital of Sweden."}
    assert client.post("/verify", json=payload).status_code == 401

    registered = client.post(
        "/auth/register",
        json={"email": "verify@example.com", "password": "a-strong-test-password"},
    ).json()
    response = client.post(
        "/verify",
        json=payload,
        headers={"Authorization": f"Bearer {registered['access_token']}"},
    )
    assert response.status_code == 200
    assert response.json()["results"][0]["label"] == "ENTAILMENT"


def test_weak_password_is_rejected(client):
    response = client.post(
        "/auth/register", json={"email": "weak@example.com", "password": "short"}
    )
    assert response.status_code == 422
