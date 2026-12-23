import json
from types import SimpleNamespace

import pytest
from google.genai import types

from review_agent.gemini_review import _provider_error, review_candidates_with_context, review_diff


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


def test_a_wrong_id_does_not_discard_the_other_assessments(monkeypatch):
    def assessment(finding_id):
        return {"finding_id": finding_id, "decision": "supported", "reasoning": "nothing handles it",
                "relevant_evidence": "x", "evidence_file": "wallet.py"}

    reply = {"assessments": [assessment("a"), assessment("made-up"), assessment("b"), assessment("b")]}
    response = SimpleNamespace(text=json.dumps(reply), candidates=None)
    client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **kwargs: response), close=lambda: None,
    )
    monkeypatch.setattr("google.genai.Client", lambda **kwargs: client)

    result = review_candidates_with_context("test-key", "test-model", [{"finding_id": "a"}, {"finding_id": "b"}], "")

    # "b" got two verdicts, so neither is used.
    assert [item.finding_id for item in result.assessments] == ["a", "made-up"]
