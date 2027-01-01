"""SupportDesk AI tests.

This file runs BEFORE any test module imports the application, so it can point every
setting at an isolated test environment:
- DATABASE_URL: a temporary SQLite file by default (see tests/helpers.py), or the MySQL
  database in TEST_DATABASE_URL. The development database in .env is never used.
- JWT_SECRET_KEY: a fixed test secret (never your real one).
- GEMINI_API_KEY: empty, so no test can call the real Gemini API by accident.
- CHECKPOINT_DB_PATH (Day 5): a temporary SQLite file for the LangGraph checkpoints, so the
  tests never read or write the real conversation memory (checkpoints.db).
"""

import os
import shutil
import tempfile
from pathlib import Path

from dotenv import dotenv_values

# 1. Where the tests store their database (folders from earlier runs are removed first)
for _old in Path(tempfile.gettempdir()).glob("supportdesk_db_test_*"):
    shutil.rmtree(_old, ignore_errors=True)
_TEST_DIR = Path(tempfile.mkdtemp(prefix="supportdesk_db_test_"))
TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{(_TEST_DIR / 'test.db').as_posix()}"

# 2. Safety check: a MySQL test database must be a separate database whose name contains "test"
if not TEST_DATABASE_URL.startswith("sqlite") and "test" not in TEST_DATABASE_URL.rsplit("/", 1)[-1]:
    raise RuntimeError("TEST_DATABASE_URL must name a separate test database (its name must contain 'test').")
if TEST_DATABASE_URL == dotenv_values(Path(__file__).resolve().parent.parent / ".env").get("DATABASE_URL"):
    raise RuntimeError("TEST_DATABASE_URL must not be the development DATABASE_URL from .env.")

# 3. Override (not just default) the settings that .env would otherwise provide
os.environ["DATABASE_URL"] = TEST_DATABASE_URL
os.environ["JWT_SECRET_KEY"] = "test-only-secret-key-0123456789-abcdefghijklmnopqrstuvwxyz"
os.environ["GEMINI_API_KEY"] = ""
os.environ["ACCESS_TOKEN_EXPIRE_MINUTES"] = "30"
os.environ["CHECKPOINT_DB_PATH"] = str(_TEST_DIR / "test_checkpoints.db")
