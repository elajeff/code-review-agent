from types import SimpleNamespace

import pytest
from google.genai import types

from review_agent.gemini_review import _provider_error, review_diff


def test_cut_off_answer_is_reported(monkeypatch):
    response = SimpleNamespace(
        text='{"summary": "", "findings": [{"file": "wal',
        candidates=[SimpleNamespace(finish_reason=types.FinishReason.MAX_TOKENS)],
    )
    client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **kwargs: response), close=lambda: None,
    )
    monkeypatch.setattr("google.genai.Client", lambda **kwargs: client)

    with pytest.raises(RuntimeError, match="cut off"):
        review_diff("test-key", "test-model", "", 8, False)


def test_server_deadline_is_reported_as_a_timeout():
    class ServerError(Exception):
        code = 504

    assert "timed out" in str(_provider_error("review", ServerError()))
