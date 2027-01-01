"""SupportDesk AI - Backend settings, read from environment variables (.env).

Secrets (database password, JWT secret) are NEVER written in the code. They come
from the .env file, which is listed in .gitignore. See .env.example for the names.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# 1. Load .env once. Variables that already exist in the environment win
#    (the tests use this to point everything at an isolated test database).
load_dotenv()

# 2. Database: a SQLAlchemy URL, e.g. mysql+pymysql://user:password@localhost:3306/supportdesk
DATABASE_URL = os.getenv("DATABASE_URL")

# 3. JWT authentication settings
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))
MIN_SECRET_LENGTH = 32

# 4. Gemini settings (used by the API and the command-line modes)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# 5. Where LangGraph saves conversation checkpoints (a local SQLite file).
#     Relative paths are resolved from the project folder, so the CLI and the API share one file.
PROJECT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DB_PATH = Path(os.getenv("CHECKPOINT_DB_PATH", "checkpoints.db"))
if not CHECKPOINT_DB_PATH.is_absolute():
    CHECKPOINT_DB_PATH = PROJECT_DIR / CHECKPOINT_DB_PATH

SECRET_HELP = (
    'Generate one with:  python -c "import secrets; print(secrets.token_urlsafe(64))"  '
    "and put it in .env as JWT_SECRET_KEY=..."
)


def require_database_url():
    """6. Return DATABASE_URL, or stop with a clear message if it is missing."""
    if not DATABASE_URL:
        raise RuntimeError(
            "DATABASE_URL is not set. Add it to .env, for example: "
            "DATABASE_URL=mysql+pymysql://supportdesk_user:your_password@localhost:3306/supportdesk"
        )
    return DATABASE_URL


def require_jwt_secret():
    """7. Return JWT_SECRET_KEY, or stop with a clear message if it is missing or too short."""
    if not JWT_SECRET_KEY or len(JWT_SECRET_KEY) < MIN_SECRET_LENGTH or "change_me" in JWT_SECRET_KEY:
        raise RuntimeError(f"JWT_SECRET_KEY is missing or too weak (at least {MIN_SECRET_LENGTH} characters). {SECRET_HELP}")
    return JWT_SECRET_KEY
