import pytest

from jarvis import claude_agent, media

REAL_EXEC = claude_agent.ClaudeAgent._exec


@pytest.fixture(autouse=True)
def no_real_claude(monkeypatch):
    """Тест, забывший подменить запуск, не должен запускать настоящий claude -p (05.12 так ушла задача «задача»)."""
    def refuse(self, *a, **k):
        pytest.fail("тест запускает настоящий claude -p: подмените ClaudeAgent._exec")
    monkeypatch.setattr(claude_agent.ClaudeAgent, "_exec", refuse)


@pytest.fixture(autouse=True)
def own_artists(monkeypatch, tmp_path):
    """Список исполнителей владельца тесты не пополняют."""
    monkeypatch.setattr(media, "ARTISTS", tmp_path / "artists.json")


@pytest.fixture
def real_exec(monkeypatch):
    """Настоящий запуск — только для тестов, которые сами задают безобидную команду."""
    monkeypatch.setattr(claude_agent.ClaudeAgent, "_exec", REAL_EXEC)
