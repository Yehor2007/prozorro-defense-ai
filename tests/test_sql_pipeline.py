import pytest

from prozorro import config
from prozorro.llm import client as llm_client
from prozorro.sql.pipeline import answer_sql_query
from tests.conftest import ScriptedLLM


@pytest.fixture
def scripted(monkeypatch):
    def install(replies):
        llm = ScriptedLLM(replies)
        monkeypatch.setattr(llm_client, "chat", llm)
        return llm

    return install


def test_happy_path_one_generation_one_narration(tmp_db, scripted):
    llm = scripted(["SELECT COUNT(*) AS n FROM tenders", "У базі 3 тендери."])
    out = answer_sql_query(tmp_db, "m", "скільки тендерів")
    assert out == "У базі 3 тендери."
    assert len(llm.calls) == 2


def test_validation_failure_is_fed_back_and_retried(tmp_db, scripted):
    llm = scripted(["DROP TABLE tenders", "SELECT COUNT(*) AS n FROM tenders", "Три."])
    out = answer_sql_query(tmp_db, "m", "скільки тендерів")
    assert out == "Три."
    retry_prompt = llm.calls[1][-1]["content"]
    assert "впав з помилкою" in retry_prompt


def test_execution_error_is_retried(tmp_db, scripted):
    llm = scripted(["SELECT nope FROM tenders", "SELECT COUNT(*) AS n FROM tenders", "Три."])
    assert answer_sql_query(tmp_db, "m", "q") == "Три."
    assert len(llm.calls) == 3


def test_gives_up_after_max_attempts_without_leaking_sql(tmp_db, scripted):
    llm = scripted(["DROP TABLE tenders"] * config.MAX_SQL_ATTEMPTS)
    out = answer_sql_query(tmp_db, "m", "q")
    assert "Не вдалося сформувати" in out
    assert "DROP" not in out
    assert len(llm.calls) == config.MAX_SQL_ATTEMPTS


def test_empty_result_skips_narration(tmp_db, scripted):
    llm = scripted(["SELECT * FROM tenders WHERE awarded_amount > 1e9"])
    out = answer_sql_query(tmp_db, "m", "q")
    assert "не повернув жодного результату" in out
    assert len(llm.calls) == 1


def test_narration_strips_fabricated_links(tmp_db, scripted):
    scripted(["SELECT COUNT(*) AS n FROM tenders", "Дивись [тут](https://evil.example)."])
    out = answer_sql_query(tmp_db, "m", "q")
    assert "http" not in out


def test_database_busy_is_not_retried_as_a_bad_query(tmp_db, scripted, monkeypatch):
    """A locked file is not the model's fault: don't burn LLM retries on it, let it propagate."""
    from prozorro.db import DatabaseBusyError
    from prozorro.sql import pipeline

    def busy(*a, **k):
        raise DatabaseBusyError("x")

    monkeypatch.setattr(pipeline, "execute_sql", busy)
    llm = scripted(["SELECT COUNT(*) AS n FROM tenders"])
    with pytest.raises(DatabaseBusyError):
        answer_sql_query(tmp_db, "m", "скільки тендерів")
    assert len(llm.calls) == 1  # one generation, no retries, no narration
