import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def _fresh_request_pacing():
    from triage.net import client
    client._next_allowed.clear()
    client._paused_until.clear()


@pytest.fixture(autouse=True)
def _private_usage_file(tmp_path, monkeypatch):
    """Tests must never touch the real request count."""
    monkeypatch.setenv("TRIAGE_USAGE_FILE", str(tmp_path / "usage.json"))


@pytest.fixture(autouse=True)
def _private_site_cache(tmp_path, monkeypatch):
    """Tests never read or write the real site cache."""
    monkeypatch.setenv("TRIAGE_SITE_DIR", str(tmp_path / "site"))
