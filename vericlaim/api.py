"""FastAPI application and authentication routes for VeriClaim Engine.

Authentication uses Argon2 password hashes and short-lived JWT access tokens.
Set JWT_SECRET_KEY to a random secret of at least 32 characters before running.
"""
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import re
import sqlite3
from typing import Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from vericlaim.nli_verifier import NLIVerificationEngine

load_dotenv()

DATABASE_PATH = os.getenv("DATABASE_PATH", "data/vericlaim.db")
JWT_ISSUER = os.getenv("JWT_ISSUER", "vericlaim-engine")
JWT_ALGORITHM = "HS256"
PASSWORD_HASHER = PasswordHasher()
BEARER = HTTPBearer(auto_error=False)
EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def _jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET_KEY", "")
    if len(secret) < 32:
        raise RuntimeError(
            "JWT_SECRET_KEY is missing or too short. Set a random secret "
            "of at least 32 characters; see .env.example."
        )
    return secret


def _connect() -> sqlite3.Connection:
    path = Path(DATABASE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def init_database() -> None:
    with _connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def _create_access_token(user_id: int, email: str) -> str:
    now = datetime.now(timezone.utc)
    lifetime = int(os.getenv("JWT_ACCESS_TOKEN_MINUTES", "30"))
    if lifetime < 1 or lifetime > 1440:
        raise RuntimeError("JWT_ACCESS_TOKEN_MINUTES must be between 1 and 1440.")
    payload = {
        "sub": str(user_id),
        "email": email,
        "iat": now,
        "exp": now + timedelta(minutes=lifetime),
        "iss": JWT_ISSUER,
    }
    return jwt.encode(payload, _jwt_secret(), algorithm=JWT_ALGORITHM)


def _token_response(user_id: int, email: str) -> dict[str, Any]:
    return {
        "access_token": _create_access_token(user_id, email),
        "token_type": "bearer",
        "expires_in": int(os.getenv("JWT_ACCESS_TOKEN_MINUTES", "30")) * 60,
    }


class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=12, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class VerifyRequest(BaseModel):
    claim: str = Field(min_length=1, max_length=5000)
    evidence: str = Field(min_length=1, max_length=10000)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_database()
    yield


app = FastAPI(
    title="VeriClaim Engine API",
    description="Authenticated API for claim verification.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(BEARER),
) -> dict[str, Any]:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A valid bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = jwt.decode(
            credentials.credentials,
            _jwt_secret(),
            algorithms=[JWT_ALGORITHM],
            issuer=JWT_ISSUER,
            options={"require": ["exp", "iat", "sub", "iss"]},
        )
        user_id = int(payload["sub"])
    except (jwt.InvalidTokenError, KeyError, TypeError, ValueError, RuntimeError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    with _connect() as connection:
        row = connection.execute(
            "SELECT id, email FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="User account no longer exists.")
    return {"id": row["id"], "email": row["email"]}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/auth/register", status_code=status.HTTP_201_CREATED)
def register(body: RegisterRequest) -> dict[str, Any]:
    email = body.email.strip().lower()
    if not EMAIL_PATTERN.fullmatch(email):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")

    password_hash = PASSWORD_HASHER.hash(body.password)
    try:
        with _connect() as connection:
            cursor = connection.execute(
                "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
                (email, password_hash, datetime.now(timezone.utc).isoformat()),
            )
            user_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    return _token_response(int(user_id), email)


@app.post("/auth/login")
def login(body: LoginRequest) -> dict[str, Any]:
    email = body.email.strip().lower()
    with _connect() as connection:
        row = connection.execute(
            "SELECT id, email, password_hash FROM users WHERE email = ?",
            (email,),
        ).fetchone()

    if row is None:
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    try:
        PASSWORD_HASHER.verify(row["password_hash"], body.password)
    except (VerifyMismatchError, InvalidHashError):
        raise HTTPException(status_code=401, detail="Incorrect email or password.")

    return _token_response(row["id"], row["email"])


@app.get("/auth/me")
def read_current_user(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return user


@app.post("/verify")
def verify_claim(
    body: VerifyRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    engine = NLIVerificationEngine()
    claims = engine.decomposer.decompose(body.claim)
    if not claims:
        raise HTTPException(status_code=422, detail="Could not find a claim to verify.")

    results = []
    for item in claims:
        result = engine.verify_claim(item, body.evidence)
        results.append(
            {
                "claim": result.claim.text,
                "label": result.label.value,
                "probabilities": result.probabilities,
                "contradiction_score": result.contradiction_score,
                "is_hallucination": result.is_hallucination,
            }
        )
    return {"user": user["email"], "results": results}
