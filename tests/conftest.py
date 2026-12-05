"""pytest 夹具：临时 SQLite、离线配置、TestClient、事件构造。"""

from __future__ import annotations

import os
import shutil
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent
for path in (ROOT, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

_TMP_ROOT = ROOT / ".pytest-tmp"
_TMP_ROOT.mkdir(parents=True, exist_ok=True)
# 注意：不要用 tempfile.mkdtemp(dir=...)——它在 Windows 沙箱里创建的目录 sqlite 打不开。
_TMP_DIR = _TMP_ROOT / f"run-{uuid.uuid4().hex[:8]}"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP_DIR / 'test.db').as_posix()}"
os.environ["SCHEDULER_ENABLED"] = "false"
os.environ["EVENT_BUS"] = "memory"
os.environ["LLM_ENABLED"] = "false"
os.environ["LLM_API_KEY"] = ""

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.db import SessionLocal, reset_db  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _cleanup_tmp_dir():
    yield
    shutil.rmtree(_TMP_DIR, ignore_errors=True)


@pytest.fixture()
def db_session():
    reset_db()
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def client():
    reset_db()
    with TestClient(app) as test_client:
        yield test_client
