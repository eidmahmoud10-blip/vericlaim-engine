# VeriClaim Engine

An automated verification engine combining **Semantic Entropy** and **Natural Language Inference (NLI)** to help detect unsupported claims and reasoning inconsistencies in large language model outputs. It now also includes an optional authenticated HTTP API.

## What it does

1. **Semantic Entropy** (`vericlaim/entropy_engine.py`) measures uncertainty in token and semantic-cluster probability distributions.
2. **NLI Verification** (`vericlaim/nli_verifier.py`) compares claims with evidence and classifies them as entailment, contradiction, or neutral.
3. **Authentication API** (`vericlaim/api.py`) provides account registration, login, signed access tokens, and a protected verification endpoint.

> The included lexical-overlap verifier is a simple baseline, not a substitute for a trained NLI model or authoritative fact-checking.

## Project structure

```text
vericlaim-engine/
├── vericlaim/
│   ├── __init__.py
│   ├── api.py                 # FastAPI routes and authentication
│   ├── entropy_engine.py      # Semantic entropy calculations
│   └── nli_verifier.py        # Claim verification
├── tests/
│   ├── test_engine.py
│   └── test_api.py            # Authentication and API tests
├── .env.example               # Example configuration (no real secrets)
└── requirements.txt
```

## Run locally

### 1. Install

Use Python 3.10 or newer:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Configure the signing secret

Copy `.env.example` to `.env`. Replace the placeholder with a random secret. Generate one with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Keep `.env` private and never commit it. The API refuses to issue or accept tokens if `JWT_SECRET_KEY` is missing or shorter than 32 characters.

### 3. Start the API

```bash
uvicorn vericlaim.api:app --reload
```

Open `http://127.0.0.1:8000/docs` to try the endpoints interactively.

## Authentication flow

1. Send `POST /auth/register` with an email and a password of at least 12 characters.
2. The API normalizes the email and stores an **Argon2 password hash** in SQLite. It never stores the original password.
3. Send `POST /auth/login` with the same credentials.
4. On successful registration or login, the API returns a signed **JWT bearer access token**. The default lifetime is 30 minutes.
5. Send the token in the header `Authorization: Bearer <access_token>` to access `GET /auth/me` and `POST /verify`.
6. The API checks the JWT signature, algorithm, issuer, and expiry, then confirms that the user account still exists.

### API endpoints

| Method | Path | Purpose | Login required |
|---|---|---|---|
| GET | `/health` | Health check | No |
| POST | `/auth/register` | Create an account | No |
| POST | `/auth/login` | Log in and receive a token | No |
| GET | `/auth/me` | Return the current account | Yes |
| POST | `/verify` | Verify a claim against evidence | Yes |

Example verification request:

```json
{
  "claim": "Stockholm is the capital of Sweden.",
  "evidence": "Stockholm is the capital of Sweden."
}
```

## Configuration

| Variable | Default | Description |
|---|---|---|
| `JWT_SECRET_KEY` | Required | Random secret, at least 32 characters |
| `JWT_ACCESS_TOKEN_MINUTES` | `30` | Token lifetime (1–1440 minutes) |
| `JWT_ISSUER` | `vericlaim-engine` | Expected JWT issuer |
| `DATABASE_PATH` | `data/vericlaim.db` | SQLite database location |

## Run tests

```bash
python -m pytest
```

## Security notes before public deployment

- Use HTTPS in production; never send passwords or bearer tokens over plain HTTP.
- Keep the signing secret in the hosting provider's secret manager, not in Git.
- Add request rate limiting and monitoring to public registration/login endpoints.
- Use a managed database and backups if the service will have real users.
- Consider email verification, password reset, refresh-token rotation, and account deletion before operating a public user service.
- Store browser tokens in secure, HttpOnly, SameSite cookies if you later build a browser frontend; avoid putting long-lived secrets in local storage.
- The current JWTs are short-lived access tokens and there is no refresh-token endpoint or logout/revocation list.
- The API uses a lightweight SQLite database suitable for local development and small prototypes, not a high-traffic deployment.

## License

Released under the MIT License.
