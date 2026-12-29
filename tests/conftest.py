import pytest


@pytest.fixture(autouse=True)
def isolate_hermes_home(monkeypatch, tmp_path):
    """Keep default discovery from ingesting the operator's conversations in tests."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "no-hermes"))
    monkeypatch.setenv("AGY_HOME", str(tmp_path / "no-agy"))
    monkeypatch.delenv("ANTIGRAVITY_CONVERSATION_ID", raising=False)
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
