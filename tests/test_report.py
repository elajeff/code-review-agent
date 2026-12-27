import subprocess
import sys

from review_agent.cli import main
from review_agent.models import AcceptedFinding, CheckResult, ReviewReport
from review_agent.report import write_report


def test_plain_pytest_does_not_run_reproduction_drafts(tmp_path):
    finding = AcceptedFinding(
        finding_id="abc123", file="wallet.py", line=2, severity="high", category="logic",
        title="Negative amount increases balance", explanation="Subtracting it increases the balance.",
        preconditions="A caller passes amount=-50.", expected_behavior="The withdrawal is rejected.",
        actual_behavior="The balance goes up.", evidence_excerpt="return balance - amount",
        confidence=0.9, priority="P1",
        reproduction_test="def test_draft():\n    open('ran.txt', 'w').close()\n",
    )
    report = ReviewReport(
        repository=str(tmp_path), base_ref="main", created_at="now", model="test-model", summary="",
        findings=[finding], rejected_findings=[], repository_checks=CheckResult(),
    )
    write_report(report, tmp_path / "review-out", draft_repros=True)

    subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider"], cwd=tmp_path, capture_output=True)

    assert list((tmp_path / "review-out" / "reproductions").glob("*.py"))
    assert not (tmp_path / "ran.txt").exists()


def test_evaluate_refuses_an_output_the_markdown_would_overwrite(tmp_path, capsys, monkeypatch):
    # Without the check this stops here, before a real request.
    monkeypatch.setattr("review_agent.cli.run_evaluation", None)

    assert main(["evaluate", "--output", str(tmp_path / "result.md")]) == 1

    assert "--output" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
