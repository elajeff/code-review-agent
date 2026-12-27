import io
import json
import subprocess
from types import SimpleNamespace

import pytest

from review_agent import cli


def finding(**overrides):
    data = {
        "file": "wallet.py", "line": 2, "severity": "high", "category": "logic",
        "title": "Negative amount increases balance",
        "explanation": "Subtracting a negative amount increases the balance.",
        "preconditions": "A caller passes amount=-50.",
        "expected_behavior": "The withdrawal is rejected.",
        "actual_behavior": "The balance goes up by 50.",
        "evidence_excerpt": "return balance - amount", "confidence": 0.9,
    }
    data.update(overrides)
    return data


@pytest.fixture
def review(tmp_path, monkeypatch):
    """Run the review command on a one-line change, with canned Gemini replies."""
    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
            cwd=tmp_path, check=True, capture_output=True,
        )

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def run(findings, assess, path="wallet.py", top="", run_from="", setting=None, summary=""):
        source = tmp_path / path
        source.parent.mkdir(exist_ok=True)
        git("init", "-b", "main")
        if setting:
            git("config", *setting)
        source.write_text(top + "def withdraw(balance, amount):\n    return balance\n", encoding="utf-8", newline="")
        git("add", ".")
        git("commit", "-m", "base")
        git("checkout", "-b", "feature")
        source.write_text(
            top + "def withdraw(balance, amount):\n    return balance - amount\n", encoding="utf-8", newline="",
        )
        git("commit", "-am", "change")

        def generate_content(model, contents, config):
            if "CANDIDATES (JSON):" not in contents:
                return SimpleNamespace(text=json.dumps({"summary": summary, "findings": findings}))
            candidates = json.loads(contents.split("CANDIDATES (JSON):\n")[1].split("\n\n---")[0])
            return SimpleNamespace(text=json.dumps({"assessments": [assess(item) for item in candidates]}))

        client = SimpleNamespace(
            models=SimpleNamespace(generate_content=generate_content), close=lambda: None,
        )
        monkeypatch.setattr("google.genai.Client", lambda **kwargs: client)
        assert cli.main(["review", "--repo", str(tmp_path / run_from)]) == 0
        return json.loads((tmp_path / ".code-review-output" / "review.json").read_text(encoding="utf-8"))

    return run


def assessment(candidate, **overrides):
    data = {
        "finding_id": candidate["finding_id"], "decision": "uncertain",
        "reasoning": "The callers are not shown.",
        "evidence_file": candidate["file"], "relevant_evidence": "return balance - amount",
    }
    data.update(overrides)
    return data


@pytest.mark.parametrize(
    "case",
    [
        {"path": "my app/wallet.py"},
        {"path": "build/wallet.py"},
        {"path": "app/wallet.py", "run_from": "app"},
        {"setting": ("color.ui", "always")},
        {"setting": ("diff.noprefix", "true")},
        {"top": "\n", "setting": ("diff.suppressBlankEmpty", "true")},
        {"top": "x = 1\n\f\n"},
        {"top": "# one\u2028line\n"},
        {"top": "# one\rline\n"},
    ],
)
def test_finding_is_kept_for_any_path_git_setting_or_line_break(review, case):
    path = case.get("path", "wallet.py")
    line = 2 + case.get("top", "").count("\n")

    report = review([finding(file=path, line=line)], assessment, **case)

    assert [(item["file"], item["line"]) for item in report["findings"]] == [(path, line)]


def test_malformed_finding_does_not_lose_the_others(review):
    report = review(
        [finding(title="Negative amount " + "x" * 200), finding(title="Broken", confidence=5)],
        assessment,
    )
    assert [item["title"][:15] for item in report["findings"]] == ["Negative amount"]
    assert [item["title"] for item in report["rejected_findings"]] == ["Broken"]
    assert "confidence" in report["rejected_findings"][0]["reason"]


def test_findings_over_the_limit_are_dropped(review, monkeypatch):
    monkeypatch.setenv("REVIEW_MAX_FINDINGS", "1")

    report = review([finding(), finding(title="Second finding")], assessment)

    assert [item["title"] for item in report["findings"]] == ["Negative amount increases balance"]


def test_context_quote_copied_with_its_line_number_counts(review):
    def assess(candidate):
        return assessment(
            candidate, decision="contradicted", relevant_evidence="   2:     return balance - amount",
        )

    report = review([finding()], assess)
    assert report["findings"] == []
    assert "contradicts" in report["rejected_findings"][0]["reason"]


def test_malformed_assessment_does_not_lose_the_others(review):
    def assess(candidate):
        if candidate["title"] == "Second finding":
            return assessment(candidate, reasoning="")
        return assessment(candidate, decision="contradicted")

    report = review([finding(), finding(title="Second finding")], assess)
    assert [item["title"] for item in report["findings"]] == ["Second finding"]
    assert report["findings"][0]["context_decision"] == "uncertain"
    assert len(report["rejected_findings"]) == 1


def test_reports_do_not_show_up_as_new_files(review, tmp_path):
    review([finding()], assessment)

    status = subprocess.run(["git", "status", "--porcelain"], cwd=tmp_path, capture_output=True, text=True)
    assert status.stdout == ""


@pytest.mark.parametrize("linked", [".code-review-output", "review.md", "reproductions"])
def test_a_link_in_the_branch_cannot_send_the_report_elsewhere(review, tmp_path, tmp_path_factory, linked):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "review.md").write_text("mine", encoding="utf-8")
    output = tmp_path / ".code-review-output"
    link = output if linked == output.name else output / linked
    link.parent.mkdir(exist_ok=True)
    try:
        link.symlink_to(outside / "review.md" if linked == "review.md" else outside, linked != "review.md")
    except OSError:
        pytest.skip("Symlinks are unavailable here")

    # The fixture asserts that the command succeeded.
    with pytest.raises(AssertionError):
        review([finding(reproduction_test="def test_x(): pass")], assessment)

    assert [path.name for path in outside.iterdir()] == ["review.md"]
    assert (outside / "review.md").read_text(encoding="utf-8") == "mine"


def test_an_existing_output_folder_is_left_alone(review, tmp_path):
    (tmp_path / ".code-review-output").mkdir()

    review([finding()], assessment)

    assert not (tmp_path / ".code-review-output" / ".gitignore").exists()


def test_a_title_the_output_encoding_lacks_does_not_stop_the_review(review, monkeypatch):
    # What Windows gives a redirected stream.
    output = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr("sys.stdout", output)

    review([finding(title="Balance \u2192 negative")], assessment)

    output.flush()
    assert b"Balance" in output.buffer.getvalue()


@pytest.mark.parametrize(("quote", "kept"), [("return balance - amount", True), ("not in the file", False)])
def test_summary_is_left_out_once_a_finding_is_rejected(review, quote, kept):
    report = review([finding(evidence_excerpt=quote)], assessment, summary="Money can be drained.")

    assert ("drained" in report["summary"]) is kept
