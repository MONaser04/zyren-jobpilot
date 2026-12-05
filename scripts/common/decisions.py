"""Google Decisions API client dedicated strictly to gemini-decision-1 (zero fallback)."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Final

import httpx

from .envutil import require_gemini_api_key
from .models import InvalidModelRequestError, ModelPolicyError, UpstreamUnavailableError
from .ratelimit import (
    GOOGLE_TRANSIENT_STATUS_CODES,
    GoogleAuthError,
    GoogleLimiter,
    GoogleQuotaError,
)

DEFAULT_DECISION_ENDPOINT: Final[str] = "https://generativelanguage.googleapis.com/v1beta/decisions"
FIXED_DECISION_MODEL: Final[str] = "gemini-decision-1"
DEFAULT_TIMEOUT_SECONDS: Final[float] = 30.0
DEFAULT_MAX_RETRIES: Final[int] = 4


@dataclass(frozen=True, slots=True)
class NoulAnswer:
    """Validated binary probability answer returned by gemini-decision-1."""

    key: str
    noul: float
    confidence: float


@dataclass(frozen=True, slots=True)
class ChoiceAnswer:
    """Validated discrete choice answer returned by gemini-decision-1."""

    key: str
    choice: str
    probabilities: dict[str, float]
    confidence: float


@dataclass(frozen=True, slots=True)
class DecisionResponse:
    """Validated response payload from POST /v1beta/decisions."""

    model: str
    answers: dict[str, NoulAnswer | ChoiceAnswer]
    total_tokens: int
    total_input_tokens: int
    total_output_tokens: int
    latency_ms: float
    raw: dict[str, Any]


def validate_decision_questions(questions: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Validate and normalize a Decisions API questions specification mapping."""
    if not isinstance(questions, dict) or not questions:
        raise InvalidModelRequestError("questions must be a non-empty dict")

    normalized: dict[str, dict[str, Any]] = {}
    for raw_key, spec in questions.items():
        key = str(raw_key or "").strip()
        if not key:
            raise InvalidModelRequestError("Question keys must be non-empty strings")
        if not isinstance(spec, dict):
            raise InvalidModelRequestError(f"Question {key!r} specification must be an object")
        q_text = str(spec.get("instructions") or spec.get("question") or "").strip()
        q_type = str(spec.get("type") or "").strip().lower()
        if not q_text:
            raise InvalidModelRequestError(f"Question {key!r} is missing 'instructions' text")
        if q_type == "noul":
            normalized[key] = {"type": "noul", "instructions": q_text}
        elif q_type == "choice":
            criteria = spec.get("criteria")
            if not isinstance(criteria, dict) or len(criteria) < 2:
                raise InvalidModelRequestError(
                    f"Choice question {key!r} must include at least 2 criteria entries"
                )
            clean_criteria = {
                str(ck).strip(): str(cv or "").strip()
                for ck, cv in criteria.items()
                if str(ck).strip() and str(cv or "").strip()
            }
            if len(clean_criteria) < 2:
                raise InvalidModelRequestError(
                    f"Choice question {key!r} must have non-empty criteria descriptions"
                )
            normalized[key] = {
                "type": "choice",
                "instructions": q_text,
                "criteria": clean_criteria,
            }
        else:
            raise InvalidModelRequestError(
                f"Unsupported question type {q_type!r} for {key!r}; expected 'noul' or 'choice'"
            )
    return normalized


def parse_decision_response(
    payload: dict[str, Any],
    *,
    requested_questions: dict[str, dict[str, Any]],
    model: str,
    latency_ms: float,
) -> DecisionResponse:
    """Validate and parse raw Google Decisions REST JSON against requested questions."""
    if not isinstance(payload, dict):
        raise UpstreamUnavailableError("Google Decisions API returned a non-object JSON payload")
    raw_answers = payload.get("answers")
    if not isinstance(raw_answers, dict):
        raise UpstreamUnavailableError("Google Decisions API response missing 'answers' object")

    parsed_answers: dict[str, NoulAnswer | ChoiceAnswer] = {}
    for q_key, q_spec in requested_questions.items():
        ans = raw_answers.get(q_key)
        if not isinstance(ans, dict):
            raise UpstreamUnavailableError(
                f"Google Decisions API response missing answer for {q_key!r}"
            )
        expected_type = q_spec["type"]
        actual_type = str(ans.get("type") or "").strip().lower()
        if actual_type != expected_type:
            raise UpstreamUnavailableError(
                f"Answer {q_key!r} type mismatch: expected {expected_type!r}, got {actual_type!r}"
            )
        conf_raw = ans.get("confidence")
        if conf_raw is None or isinstance(conf_raw, bool):
            raise UpstreamUnavailableError(f"Answer {q_key!r} missing numeric 'confidence'")
        confidence = float(conf_raw)
        if expected_type == "noul":
            if "noul" not in ans or isinstance(ans["noul"], bool):
                raise UpstreamUnavailableError(f"Noul answer {q_key!r} missing numeric 'noul'")
            score = float(ans["noul"])
            parsed_answers[q_key] = NoulAnswer(key=q_key, noul=score, confidence=confidence)
        else:
            choice_val = str(ans.get("choice") or "").strip()
            allowed_choices = set(q_spec["criteria"].keys())
            if choice_val not in allowed_choices:
                raise UpstreamUnavailableError(
                    f"Choice answer {q_key!r} returned unexpected choice {choice_val!r}"
                )
            raw_probs = ans.get("probabilities") or {}
            probs: dict[str, float] = {}
            if isinstance(raw_probs, dict):
                for pk, pv in raw_probs.items():
                    if not isinstance(pv, bool):
                        probs[str(pk)] = float(pv)
            parsed_answers[q_key] = ChoiceAnswer(
                key=q_key,
                choice=choice_val,
                probabilities=probs,
                confidence=confidence,
            )

    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    total_tokens = int(usage.get("total_tokens", 0) or 0)
    total_input_tokens = int(usage.get("total_input_tokens", total_tokens) or 0)
    total_output_tokens = int(usage.get("total_output_tokens", 0) or 0)

    return DecisionResponse(
        model=model,
        answers=parsed_answers,
        total_tokens=total_tokens,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        latency_ms=float(latency_ms),
        raw=payload,
    )


class GoogleDecisionClient:
    """Pooled HTTP client for Google Decisions API locked to gemini-decision-1 (NO fallback)."""

    def __init__(
        self,
        *,
        model: str = FIXED_DECISION_MODEL,
        endpoint: str = DEFAULT_DECISION_ENDPOINT,
        api_key: str | None = None,
        limiter: GoogleLimiter | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        max_connections: int = 16,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if str(model or "").strip() != FIXED_DECISION_MODEL:
            raise ModelPolicyError(
                f"Decision client strictly requires {FIXED_DECISION_MODEL!r} with NO fallback; got {model!r}"
            )
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")

        self.model = FIXED_DECISION_MODEL
        self.endpoint = str(endpoint or DEFAULT_DECISION_ENDPOINT).strip()
        self._api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self.limiter = limiter or GoogleLimiter()
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        limits = httpx.Limits(
            max_connections=max(2, int(max_connections)),
            max_keepalive_connections=max(2, int(max_connections)),
        )
        self._client = httpx.Client(
            timeout=self.timeout_s,
            limits=limits,
            transport=transport,
        )

    def close(self) -> None:
        """Close the underlying pooled HTTP client."""
        self._client.close()

    def __enter__(self) -> GoogleDecisionClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _resolve_api_key(self) -> str:
        if self._api_key:
            return self._api_key
        key = require_gemini_api_key()
        self._api_key = key
        return key

    def evaluate(
        self,
        *,
        input_text: str,
        questions: dict[str, dict[str, Any]],
        conn: sqlite3.Connection | None = None,
        record_usage: bool = True,
    ) -> DecisionResponse:
        """Evaluate input_text against questions strictly via gemini-decision-1 (no fallback)."""
        clean_input = str(input_text or "").strip()
        if not clean_input:
            raise InvalidModelRequestError("Decision input_text must be non-empty")
        norm_questions = validate_decision_questions(questions)
        api_key = self._resolve_api_key()

        body = {
            "model": self.model,
            "input": clean_input,
            "questions": norm_questions,
        }
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        qs_chars = sum(len(json.dumps(q, ensure_ascii=False)) for q in norm_questions.values())
        # German/multilingual postings tokenize denser (~3.15 chars/token) than ASCII English.
        est_tokens = max(120, int((len(clean_input) + qs_chars) / 3.15) + 32)

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if conn is not None:
                self.limiter.acquire(conn)
            else:
                self.limiter.wait_local_slot(estimated_tokens=est_tokens)

            t0 = time.monotonic()
            try:
                resp = self._client.post(self.endpoint, json=body, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise UpstreamUnavailableError(
                        f"Google Decisions transport/timeout failure after {attempt + 1} attempts: {type(exc).__name__}: {exc}"
                    ) from exc
                wait_s = self.limiter.backoff_delay(attempt)
                self.limiter.push_local_cooldown(wait_s)
                time.sleep(wait_s)
                continue

            latency_ms = (time.monotonic() - t0) * 1000.0
            status = resp.status_code

            if status in (401, 403):
                raise GoogleAuthError(
                    f"Google Decisions auth failed (HTTP {status}; check Gemini_API_KEY)"
                )
            if status == 402:
                raise GoogleQuotaError(
                    f"Google Decisions billing/quota exhausted (HTTP 402)"
                )
            if status in (400, 404, 422):
                detail = resp.text[:400]
                raise InvalidModelRequestError(
                    f"Google Decisions rejected request (HTTP {status}, no fallback): {detail}"
                )
            if status in GOOGLE_TRANSIENT_STATUS_CODES:
                retry_after = resp.headers.get("retry-after")
                last_exc = UpstreamUnavailableError(
                    f"Google Decisions transient HTTP {status}: {resp.text[:300]}"
                )
                if attempt >= self.max_retries:
                    raise last_exc
                wait_s = self.limiter.backoff_delay(attempt, retry_after_header=retry_after)
                self.limiter.push_local_cooldown(wait_s)
                time.sleep(wait_s)
                continue
            if status >= 400:
                raise UpstreamUnavailableError(
                    f"Google Decisions unexpected HTTP {status}: {resp.text[:300]}"
                )

            try:
                payload = json.loads(resp.text)
            except ValueError as exc:
                raise UpstreamUnavailableError(
                    f"Google Decisions returned invalid JSON: {exc}"
                ) from exc

            parsed = parse_decision_response(
                payload,
                requested_questions=norm_questions,
                model=self.model,
                latency_ms=latency_ms,
            )
            if conn is not None and record_usage:
                GoogleLimiter.record_call(
                    conn,
                    requests_delta=1,
                    input_tokens_delta=parsed.total_input_tokens,
                )
            return parsed

        raise UpstreamUnavailableError(
            f"Google Decisions exhausted retries without response: {last_exc}"
        )
