"""Save a review as JSON and human-readable Markdown."""

from __future__ import annotations

from pathlib import Path

from .models import ReviewReport


def make_output_dir(output_dir: Path) -> None:
    """Create the report folder. A folder made here ignores itself, so reports aren't committed by accident.

    An existing folder may hold other files, so it gets no .gitignore.
    """
    if output_dir.exists():
        return
    output_dir.mkdir(parents=True)
    (output_dir / ".gitignore").write_text("*\n", encoding="utf-8")


def refuse_links(output_dir: Path, repo: Path) -> None:
    """Stop if a link inside the repository would make the report overwrite a file somewhere else."""
    written = [output_dir / name for name in ("review.json", "review.md", "reproductions")]
    drafts = output_dir.glob("reproductions/draft_*.py")
    for path in [*output_dir.parents, output_dir, *written, *drafts]:
        if path.is_relative_to(repo) and path.is_symlink():
            raise ValueError(f"{path} is a link, so the report isn't written there. Remove it or choose another --output.")


def write_report(report: ReviewReport, output_dir: Path, draft_repros: bool = False) -> tuple[Path, Path]:
    make_output_dir(output_dir)
    json_path = output_dir / "review.json"
    md_path = output_dir / "review.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    lines = [
        "# Code review report", "", f"- **Repository:** `{report.repository}`",
        f"- **Base:** `{report.base_ref}`", f"- **Model:** `{report.model}`",
        f"- **Generated:** {report.created_at}",
        *[f"- **Not reviewed:** `{path}` (over 150 kB, not UTF-8 or a link)" for path in report.skipped_files],
        "", "## Summary", "",
        report.summary or "No summary provided.", "",
        "## Context retrieved", "",
        report.context_summary or "No context retrieval summary was recorded.", "",
        f"## Findings ({len(report.findings)})", "",
    ]
    if report.findings:
        lines.extend(["Gemini suggested these and they passed the source checks. Confirm each one before acting on it.", ""])
    else:
        lines.append("No findings passed the checks. That doesn't mean the change has no bugs.")
    for index, finding in enumerate(report.findings, 1):
        lines.extend([
            f"### {index}. [{finding.priority}] {finding.title}", "",
            f"- **Location:** `{finding.file}:{finding.line}`",
            f"- **Severity:** {finding.severity} · **Review order:** {finding.priority} · **Category:** {finding.category}",
            f"- **Context check:** {finding.context_decision} — {finding.context_notes}",
            f"- **Model confidence:** {finding.confidence:.0%} (Gemini's own estimate)", "",
            finding.explanation, "", f"- **When it occurs:** {finding.preconditions}",
            f"- **Expected:** {finding.expected_behavior}", f"- **Actual:** {finding.actual_behavior}",
            "", "Evidence excerpt:", "", "```python", finding.evidence_excerpt, "```", "",
        ])
        if finding.reproduction_hint:
            lines.extend([f"**Suggested reproduction:** {finding.reproduction_hint}", ""])
        if draft_repros and finding.reproduction_test.strip():
            repro_dir = output_dir / "reproductions"
            repro_dir.mkdir(parents=True, exist_ok=True)
            # Not test_*.py, so a plain pytest run does not collect and execute it.
            repro_path = repro_dir / f"draft_{finding.finding_id}.py"
            banner = (
                '"""AI-generated reproduction draft; review before running. Not a security sandbox."""\n'
                "# Only use this test on a repository you trust. Review imports and side effects first.\n\n"
            )
            repro_path.write_text(banner + finding.reproduction_test.strip() + "\n", encoding="utf-8")
            lines.extend([f"**Reproduction test draft:** `{repro_path.relative_to(output_dir).as_posix()}` (NOT RUN)", ""])
    lines.extend(["## Repository test run", "", f"- **Status:** {report.repository_checks.status}",
                  f"- **Duration:** {report.repository_checks.duration_seconds:.2f}s", f"- **Note:** {report.repository_checks.note}", ""])
    if report.repository_checks.output_excerpt:
        lines.extend(["```text", report.repository_checks.output_excerpt, "```", ""])
    lines.extend(["## Rejected candidates", ""])
    if report.rejected_findings:
        for rejected in report.rejected_findings:
            lines.append(f"- `{rejected.file}:{rejected.line or '?'}` **{rejected.title}** — {rejected.reason}")
    else:
        lines.append("None.")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
