"""The checks a Gemini reply goes through, shared by review and evaluate."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from .context import ContextBundle, build_context_bundle
from .evidence import apply_context_assessments, validate_findings
from .gemini_review import review_candidates_with_context
from .git_diff import ChangedFile
from .models import AcceptedFinding, ContextReviewResponse, RejectedFinding, ReviewResponse


@dataclass
class CheckedReview:
    first_pass: list[AcceptedFinding]
    findings: list[AcceptedFinding]
    rejected: list[RejectedFinding]
    context: ContextBundle
    context_status: Literal["disabled", "not_needed", "unavailable", "completed", "failed"]
    context_error: str = ""


def check_response(
    repo: Path,
    changed_files: list[ChangedFile],
    response: ReviewResponse,
    api_key: str,
    model: str,
    max_context_chars: int,
    use_context: bool = True,
    context_call: Callable[..., ContextReviewResponse] = review_candidates_with_context,
) -> CheckedReview:
    """Check the findings against the source, then against related code with one more request."""
    first_pass, rejected = validate_findings(repo, changed_files, response.findings)
    checked = CheckedReview(
        first_pass=first_pass,
        findings=first_pass,
        rejected=response.rejected + rejected,
        context=ContextBundle("", 0, 0, False, 0),
        context_status="not_needed" if use_context else "disabled",
    )
    if not use_context or not first_pass:
        return checked

    checked.context = build_context_bundle(
        repo, first_pass, changed_files=changed_files, max_chars=max_context_chars
    )
    if not checked.context.text:
        checked.context_status = "unavailable"
        checked.findings = _mark_unverified(first_pass, {
            "context_notes": "No additional context could be retrieved within the current policy; static candidate remains unverified.",
        })
        return checked

    candidates = [finding.context_candidate_payload() for finding in first_pass]
    try:
        assessments = context_call(api_key, model, candidates, checked.context.text)
    except RuntimeError as exc:
        # Preserve first-pass candidates if the optional context request fails.
        checked.context_status = "failed"
        checked.context_error = str(exc)
        checked.findings = _mark_unverified(first_pass, {
            "context_notes": "Context request failed; first-pass candidate remains unverified.",
            "verification_status": "Context request failed; defect not proven",
        })
        return checked

    checked.context_status = "completed"
    checked.findings, contradicted = apply_context_assessments(
        first_pass, assessments, context_text=checked.context.text
    )
    checked.rejected += contradicted
    return checked


def _mark_unverified(findings: list[AcceptedFinding], notes: dict[str, str]) -> list[AcceptedFinding]:
    return [finding.model_copy(update={"context_decision": "uncertain", **notes}) for finding in findings]
