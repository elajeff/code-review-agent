"""CLI entry point for reviewing the current branch's Python diff."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from .checks import run_pytest_once
from .config import load_settings
from .evaluation import load_cases, run_evaluation, write_evaluation
from .gemini_review import review_diff
from .git_diff import find_repo_root, get_python_diff, leave_out_unreadable
from .models import CheckResult, ReviewReport
from .report import refuse_links, write_report
from .review_steps import check_response


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="code-review-agent", description="Evidence-based review of a Python Git diff.")
    sub = parser.add_subparsers(dest="command", required=True)
    review = sub.add_parser("review", help="Review the current branch against a base branch.")
    review.add_argument("--repo", default=".", help="Path to the Git repository (default: current directory).")
    review.add_argument("--base", default="main", help="Base branch/ref, e.g. main or origin/main.")
    review.add_argument("--output", default=".code-review-output", help="Directory for Markdown/JSON report.")
    review.add_argument("--run-tests", action="store_true", help="Ask for confirmation, then run the trusted repo's pytest suite once.")
    review.add_argument("--draft-repros", action="store_true", help="Ask Gemini for focused pytest drafts for only suitable findings. Drafts are not run.")

    evaluate = sub.add_parser("evaluate", help="Run a small labeled bug/clean diff set to estimate false positives and missed bugs.")
    evaluate.add_argument("--limit", type=int, default=4, help="Number of labeled cases to run (default: 4).")
    evaluate.add_argument("--no-context", action="store_true", help="Use one Gemini request per case; skip the optional context comparison.")
    evaluate.add_argument("--output", default=".code-review-output/evaluation.json", help="JSON output path; a Markdown report is also written.")
    return parser


def _run_evaluation(args: argparse.Namespace) -> int:
    try:
        if Path(args.output).suffix.lower() == ".md":
            raise ValueError("--output is the JSON file, and the Markdown report is saved next to it. Use a .json name.")
        settings = load_settings()
        cases = load_cases(args.limit)
        request_limit = len(cases) * (1 if args.no_context else 2)
        mode = "one-pass only" if args.no_context else "one pass plus at most one context request per candidate case"
        print(f"Evaluating {len(cases)} labeled cases with {settings.gemini_model} ({mode}).")
        print(f"Maximum provider requests for this run: {request_limit}; automatic SDK retries are disabled.")
        result = run_evaluation(
            settings.gemini_api_key,
            settings.gemini_model,
            cases,
            settings.max_findings,
            use_context=not args.no_context,
            max_context_chars=settings.max_context_chars,
        )
        output = Path(args.output).expanduser()
        if not output.is_absolute():
            output = (Path.cwd() / output).resolve()
        json_path, md_path = write_evaluation(result, output)
        baseline = result.get("baseline_metrics", {})
        metrics = result["metrics"]
        print(f"\nStatus: {result['status']}")
        print(
            f"One-pass baseline: {baseline.get('true_positive_cases', 0)}/"
            f"{baseline.get('bug_cases', 0)} bug cases detected; "
            f"{baseline.get('false_positive_findings', 0)} false-positive findings."
        )
        if not args.no_context:
            print(
                f"After context: {metrics['true_positive_cases']}/{metrics['bug_cases']} "
                f"bug cases detected; {metrics['false_positive_findings']} false-positive findings."
            )
        print(f"Provider requests attempted: {result.get('model_requests', 0)}")
        if result.get("failure"):
            failure = result["failure"]
            print(
                f"Stopped at {failure['case_id']} ({failure['stage']}): {failure['message']}",
                file=sys.stderr,
            )
            if result.get("unprocessed_case_ids"):
                print("Not run: " + ", ".join(result["unprocessed_case_ids"]), file=sys.stderr)
        print(f"Reports saved to:\n  {md_path}\n  {json_path}")
        return 0 if result["complete"] else 1
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def _run_review(args: argparse.Namespace) -> int:
    try:
        repo = find_repo_root(Path(args.repo).expanduser().resolve())
        # Not resolve(), which would follow a link before refuse_links sees it.
        output_dir = Path(os.path.abspath(repo / Path(args.output).expanduser()))
        refuse_links(output_dir, repo)
        settings = load_settings()
        diff_text, changed_files = get_python_diff(repo, args.base, max_chars=settings.max_diff_chars)
        if not diff_text.strip() or not changed_files:
            print(
                "No added Python lines found. Only committed changes are reviewed, so commit your work first. "
                "Deletion-only changes are skipped too; check those yourself or choose another --base."
            )
            return 0

        diff_text, changed_files, skipped = leave_out_unreadable(repo, diff_text, changed_files)
        if skipped:
            print(f"Not reviewed (over 150 kB, not UTF-8 or a link): {', '.join(skipped)}")
        if not changed_files:
            return 0

        print(f"Reviewing {len(changed_files)} changed Python file(s) against {args.base} with {settings.gemini_model}...")
        model_response = review_diff(
            settings.gemini_api_key, settings.gemini_model, diff_text,
            settings.max_findings, args.draft_repros,
        )
        checked = check_response(
            repo, changed_files, model_response,
            settings.gemini_api_key, settings.gemini_model, settings.max_context_chars,
        )
        findings, context_bundle = checked.findings, checked.context
        if context_bundle.text:
            budget_note = (
                "Some source was omitted due to a configured limit."
                if context_bundle.truncated
                else "No context budget limit was reached."
            )
            context_summary = (
                f"Retrieved {context_bundle.chars_used:,} characters across "
                f"{context_bundle.blocks_added} bounded context block(s); examined "
                f"{context_bundle.files_scanned} Python source file(s). "
                f"Budget: {settings.max_context_chars:,} characters. {budget_note}"
            )
        else:
            context_summary = "No related code was available."

        if checked.context_status == "not_needed":
            context_summary = "No candidate passed the initial deterministic checks, so no contextual model request was made."

        if context_bundle.text:
            print(
                f"Context check: {context_bundle.blocks_added} bounded source block(s), "
                f"{context_bundle.chars_used:,} characters from up to {context_bundle.files_scanned} Python files scanned."
            )
        if checked.context_status == "failed":
            print(
                f"Warning: context check unavailable: {checked.context_error}; keeping the first-pass findings.",
                file=sys.stderr,
            )
            context_summary += f" The contextual model request failed ({checked.context_error}); the first-pass findings were kept."

        checks = CheckResult(note="Not run. Use --run-tests to execute pytest once after explicit confirmation.")
        if args.run_tests:
            print("\nWARNING: this will execute code in the repository via pytest. Only continue for a repository you trust.")
            try:
                confirmation = input("Type RUN TESTS to continue: ").strip()
            except (EOFError, KeyboardInterrupt):
                confirmation = ""
            if confirmation == "RUN TESTS":
                checks = run_pytest_once(repo)
            else:
                checks = CheckResult(note="Not run because explicit confirmation was not supplied.")

        # Gemini wrote the summary before the checks, so it may describe a finding they rejected.
        summary = model_response.summary
        if checked.rejected:
            summary = "Left out, because it may describe a rejected finding."

        report = ReviewReport(
            repository=str(repo),
            base_ref=args.base,
            created_at=datetime.now(UTC).isoformat(),
            model=settings.gemini_model,
            summary=summary,
            findings=findings,
            rejected_findings=checked.rejected,
            repository_checks=checks,
            context_summary=context_summary,
            skipped_files=skipped,
        )
        json_path, md_path = write_report(report, output_dir, draft_repros=args.draft_repros)
        print(f"\nAccepted candidates: {len(findings)}")
        print(f"Rejected by evidence filters: {len(checked.rejected)}")
        for finding in findings:
            print(
                f"{finding.priority} {finding.file}:{finding.line} {finding.title} "
                f"(context: {finding.context_decision})"
            )
        print(f"\nReports written to:\n  {md_path}\n  {json_path}")
        if args.draft_repros:
            print("Any generated reproduction tests are drafts only; inspect before running.")
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    # Redirected output on Windows uses the ANSI code page, which can't encode every title.
    sys.stdout.reconfigure(errors="backslashreplace")
    args = build_parser().parse_args(argv)
    if args.command == "evaluate":
        return _run_evaluation(args)
    if args.command == "review":
        return _run_review(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
