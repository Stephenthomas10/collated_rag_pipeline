"""
app/guardrails/output_guardrail.py
------------------------------------
Output guardrail: checks the agent's answer before returning to the caller.

Checks (in order):
  1. Evidence strength check: if average retrieval score is below threshold,
     replace answer with conservative fallback message.
  2. PII / secret pattern detection in the answer text.
  3. Blocked output content patterns (regex-based).

The grounding check is the most important check: it ensures the system
does not hallucinate confidently when retrieval returned weak evidence.
"""
from __future__ import annotations

import re
from typing import Any

import structlog

from app.core.logging import LogField
from app.models.query import GuardrailResult, QueryResponse, SourceCitation
from app.specs.loader import get_spec

log = structlog.get_logger(__name__)


class OutputGuardrail:
    """Validates agent responses before they are returned to the caller."""

    def _load_policy(self) -> dict:
        spec = get_spec("guardrail_spec")
        return spec.get("output_guardrails", {})

    def check(
        self,
        response: QueryResponse,
        run_id: str = "",
    ) -> GuardrailResult:
        """Run all output guardrail checks.

        Args:
            response: The response object to validate (may be mutated).
            run_id: Trace/run ID for log correlation.

        Returns:
            GuardrailResult. If passed=False, the caller should replace
            the answer with the blocked_reason message.
        """
        policy = self._load_policy()
        flags: list[str] = []
        answer = response.answer

        # ------------------------------------------------------------------
        # 1. Evidence strength / grounding check
        # ------------------------------------------------------------------
        weak_threshold = policy.get("weak_evidence_threshold", 0.40)
        if response.sources:
            avg_score = _average_score(response.sources)
            if avg_score < weak_threshold:
                flags.append("weak_evidence")
                weak_msg = policy.get(
                    "weak_evidence_message",
                    "I don't have sufficient information to answer this question confidently.",
                )
                log.warning(
                    "guardrail.weak_evidence",
                    avg_score=round(avg_score, 3),
                    threshold=weak_threshold,
                    **{LogField.RUN_ID: run_id},
                )
                return GuardrailResult(
                    passed=False,
                    stage="output",
                    flags=flags,
                    blocked_reason=weak_msg,
                )

        # ------------------------------------------------------------------
        # 2. Blocked output patterns (PII, secrets, etc.)
        # ------------------------------------------------------------------
        blocked_patterns = policy.get("blocked_output_patterns", [])
        for pattern in blocked_patterns:
            if re.search(pattern, answer, re.IGNORECASE):
                flags.append("pii_or_secret_detected")
                log.error(
                    "guardrail.output_blocked",
                    reason="pii_or_secret_detected",
                    pattern=pattern,
                    **{LogField.RUN_ID: run_id},
                )
                return GuardrailResult(
                    passed=False,
                    stage="output",
                    flags=flags,
                    blocked_reason="The response was blocked because it may contain sensitive information.",
                )

        # ------------------------------------------------------------------
        # All checks passed
        # ------------------------------------------------------------------
        log.debug("guardrail.output_passed", **{LogField.RUN_ID: run_id})
        return GuardrailResult(passed=True, stage="output", flags=flags)


def _average_score(sources: list[SourceCitation]) -> float:
    """Calculate average relevance score across sources."""
    scores = [s.relevance_score for s in sources if s.relevance_score is not None]
    if not scores:
        return 1.0  # No sources → assume not weak (other checks apply)
    return sum(scores) / len(scores)


# Module-level singleton
_output_guardrail: OutputGuardrail | None = None


def get_output_guardrail() -> OutputGuardrail:
    global _output_guardrail
    if _output_guardrail is None:
        _output_guardrail = OutputGuardrail()
    return _output_guardrail
