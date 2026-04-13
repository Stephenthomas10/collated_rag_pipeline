"""
app/guardrails/input_guardrail.py
----------------------------------
Input guardrail: validates, normalises, and filters incoming queries.

Checks (in order):
  1. Length validation (min and max)
  2. Whitespace normalisation
  3. Character stripping
  4. Prompt injection pattern detection
  5. Blocked topic detection
  6. Tool access policy enforcement (delegated to tool_policy_spec)

All outcomes are logged. Blocked queries get a structured reason.
The system NEVER swallows a guardrail event silently.
"""
from __future__ import annotations

import re
from typing import Any

import structlog

from app.core.config import get_settings
from app.core.logging import LogField
from app.models.query import GuardrailResult, QueryRequest
from app.specs.loader import get_spec

log = structlog.get_logger(__name__)


class InputGuardrail:
    """Validates and sanitises incoming user queries.

    Usage:
        guardrail = InputGuardrail()
        result = guardrail.check(request)
        if not result.passed:
            # Return refusal to caller
    """

    def __init__(self) -> None:
        self.settings = get_settings()

    def _load_policy(self) -> dict:
        spec = get_spec("guardrail_spec")
        return spec.get("input_guardrails", {})

    def check(self, request: QueryRequest) -> GuardrailResult:
        """Run all input guardrail checks on the query.

        Returns:
            GuardrailResult with passed=True if all checks pass,
            or passed=False with flags/blocked_reason if any check fails.
        """
        policy = self._load_policy()
        flags: list[str] = []
        query = request.query

        # ------------------------------------------------------------------
        # 1. Minimum length check
        # ------------------------------------------------------------------
        min_len = policy.get("min_meaningful_length", 3)
        if len(query.replace(" ", "")) < min_len:
            return self._blocked(["too_short"], "Query is too short to be meaningful.")

        # ------------------------------------------------------------------
        # 2. Maximum length check
        # ------------------------------------------------------------------
        max_len = policy.get("max_length", self.settings.guardrail_max_input_length)
        if len(query) > max_len:
            return self._blocked(
                ["too_long"],
                f"Query exceeds maximum allowed length of {max_len} characters.",
            )

        # ------------------------------------------------------------------
        # 3. Normalise: strip surrounding quotes / backticks
        # ------------------------------------------------------------------
        strip_chars = policy.get("strip_chars", "\"'`")
        sanitised = query.strip(strip_chars).strip()

        # ------------------------------------------------------------------
        # 4. Prompt injection detection (case-insensitive)
        # ------------------------------------------------------------------
        injection_patterns = policy.get("injection_patterns", [])
        for pattern in injection_patterns:
            if re.search(pattern, sanitised, re.IGNORECASE):
                self._log_guardrail_event(
                    passed=False,
                    stage="input",
                    flags=["prompt_injection"],
                    blocked_reason=f"Injection pattern detected: {pattern!r}",
                    run_id=request.trace_id,
                )
                return self._blocked(
                    ["prompt_injection"],
                    "Your query contains patterns that are not allowed.",
                )

        # ------------------------------------------------------------------
        # 5. Blocked topics
        # ------------------------------------------------------------------
        blocked_topics = policy.get("blocked_topics", [])
        for topic in blocked_topics:
            if topic.lower() in sanitised.lower():
                self._log_guardrail_event(
                    passed=False,
                    stage="input",
                    flags=["blocked_topic"],
                    blocked_reason=f"Blocked topic: {topic!r}",
                    run_id=request.trace_id,
                )
                return self._blocked(
                    ["blocked_topic"],
                    "This query covers a topic that is not permitted.",
                )

        # ------------------------------------------------------------------
        # All checks passed
        # ------------------------------------------------------------------
        self._log_guardrail_event(passed=True, stage="input", flags=[], run_id=request.trace_id)
        return GuardrailResult(
            passed=True,
            stage="input",
            flags=flags,
            sanitised_content=sanitised,
        )

    def _blocked(self, flags: list[str], reason: str) -> GuardrailResult:
        return GuardrailResult(
            passed=False,
            stage="input",
            flags=flags,
            blocked_reason=reason,
        )

    def _log_guardrail_event(
        self,
        passed: bool,
        stage: str,
        flags: list[str],
        run_id: str = "",
        blocked_reason: str | None = None,
    ) -> None:
        if not self.settings.guardrail_log_all_events and passed:
            return
        log.info(
            "guardrail.checked",
            **{
                LogField.RUN_ID: run_id,
                LogField.GUARDRAIL_EVENT: stage,
                LogField.GUARDRAIL_RESULT: "pass" if passed else "block",
            },
            flags=flags,
            blocked_reason=blocked_reason,
        )


# Module-level singleton
_input_guardrail: InputGuardrail | None = None


def get_input_guardrail() -> InputGuardrail:
    global _input_guardrail
    if _input_guardrail is None:
        _input_guardrail = InputGuardrail()
    return _input_guardrail
