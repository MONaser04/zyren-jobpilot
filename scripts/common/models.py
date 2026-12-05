"""Configuration loader, family separation validator, and congestion-discriminating ModelRouter."""

from __future__ import annotations

import logging
import random
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Final, Sequence

import httpx

if __package__:
    from .envutil import require_secret
    from .jsonutil import parse_and_validate_json
    from .ratelimit import NimAuthError, NimLimiter, QuotaExhaustedError, parse_retry_after
else:
    from common.envutil import require_secret
    from common.jsonutil import parse_and_validate_json
    from common.ratelimit import NimAuthError, NimLimiter, QuotaExhaustedError, parse_retry_after

logger = logging.getLogger(__name__)

DEFAULT_MODELS_PATH: Final[Path] = Path("/workspace/config/models.yaml")
NVIDIA_CHAT_URL: Final[str] = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_CHAT_TIMEOUT_SECONDS: Final[float] = 180.0

CONGESTION_STATUS_CODES: Final[frozenset[int]] = frozenset({404, 500, 502, 503, 504})
TRANSIENT_HTTP_CONGESTION_CODES: Final[frozenset[int]] = frozenset({500, 502, 503, 504})
DEFAULT_BREAKER_COOLDOWN_SECONDS: Final[float] = 45.0
DEFAULT_MAX_BREAKER_COOLDOWN_SECONDS: Final[float] = 240.0
FORMAT_DOWNGRADE_ORDER: Final[tuple[str, ...]] = (
    "json_schema_strict",
    "json_object",
    "plain_text",
)
REASONING_DOWNGRADE_ORDER: Final[tuple[str, ...]] = ("high", "low", "none")


class ModelPolicyError(ValueError):
    """Raised when models.yaml violates family-separation or capability requirements."""


class InvalidModelRequestError(RuntimeError):
    """Raised on persistent HTTP 400/422 non-congestion request errors without fallback."""


class UpstreamUnavailableError(RuntimeError):
    """Raised when every model in the role chain fails with congestion or is degraded."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Capabilities and defaults for one configured NVIDIA NIM chat model."""

    id: str
    family: str
    context: int
    completion_cap: int
    max_tokens: int
    reasoning: str
    structured_output: bool
    json_schema_strict: bool
    reasoning_mode: str = "effort"
    reasoning_budget: int | None = None


@dataclass(frozen=True, slots=True)
class ModelsConfig:
    """Validated role chains, fixed critic model, capability table, and retrieval IDs."""

    analyzer_chain: tuple[str, ...]
    drafter_chain: tuple[str, ...]
    critic_id: str
    critic_family: str
    specs: dict[str, ModelSpec]
    retrieval_embed: str
    retrieval_rerank: str

    def chain_for_role(self, role: str) -> tuple[str, ...]:
        """Return ordered model IDs for 'analyzer', 'drafter', or 'critic'."""
        norm = role.strip().lower()
        if norm == "analyzer":
            return self.analyzer_chain
        if norm == "drafter":
            return self.drafter_chain
        if norm == "critic":
            return (self.critic_id,)
        raise ValueError(f"Unknown LLM role {role!r}")


@dataclass(slots=True)
class RouterResponse:
    """Structured result from ModelRouter including fallback and family degradation flags."""

    content: str
    reasoning_content: str | None
    finish_reason: str | None
    model_used: str
    primary_model: str
    fallback_used: bool
    same_family_degraded: bool
    format_used: str
    reasoning_used: str
    usage: dict[str, Any] = field(default_factory=dict)
    attempts: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class JsonCompletionResult:
    """Result from ModelRouter.complete_json including parsed data or schema violations."""

    parsed: dict[str, Any] | None
    violations: list[str]
    response: RouterResponse
    retry_used: bool = False


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "~", ""):
        return None
    if val.isdigit() or (val.startswith("-") and val[1:].isdigit()):
        return int(val)
    try:
        return float(val)
    except ValueError:
        return val


def parse_models_yaml(text: str) -> dict[str, Any]:
    """Deterministically parse the config/models.yaml YAML subset without third-party PyYAML."""
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        no_comment = _strip_yaml_comment(raw_line).rstrip()
        if not no_comment.strip():
            continue
        indent = len(no_comment) - len(no_comment.lstrip(" "))
        lines.append((indent, no_comment.strip()))

    def _parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(lines):
            return {}, idx
        first_indent, first_content = lines[idx]
        if first_content.startswith("- "):
            items: list[Any] = []
            while idx < len(lines) and lines[idx][0] == first_indent and lines[idx][1].startswith("- "):
                item_str = lines[idx][1][2:].strip()
                items.append(_parse_yaml_scalar(item_str))
                idx += 1
            return items, idx

        mapping: dict[str, Any] = {}
        while idx < len(lines):
            indent, content = lines[idx]
            if indent < min_indent or indent != first_indent:
                break
            if content.startswith("- "):
                break
            if ":" not in content:
                raise ValueError(f"Malformed YAML line: {content!r}")
            raw_key, raw_rest = content.split(":", 1)
            key = str(_parse_yaml_scalar(raw_key.strip()))
            rest = raw_rest.strip()
            if rest:
                mapping[key] = _parse_yaml_scalar(rest)
                idx += 1
            else:
                if idx + 1 < len(lines) and lines[idx + 1][0] > indent:
                    nested, idx = _parse_block(idx + 1, lines[idx + 1][0])
                    mapping[key] = nested
                else:
                    mapping[key] = {}
                    idx += 1
        return mapping, idx

    parsed, _ = _parse_block(0, lines[0][0] if lines else 0)
    if not isinstance(parsed, dict):
        raise ValueError("models.yaml root must be a mapping")
    return parsed


def _derive_family(model_id: str) -> str:
    return model_id.split("/", 1)[0].strip().lower() if "/" in model_id else model_id.strip().lower()


def load_models_config(models_path: Path = DEFAULT_MODELS_PATH) -> ModelsConfig:
    """Load config/models.yaml and enforce primary critic-family separation at load time."""
    raw = parse_models_yaml(models_path.read_text(encoding="utf-8"))
    llm_cfg = raw.get("llm") or {}
    models_tbl = raw.get("models") or {}
    retrieval_cfg = raw.get("retrieval") or {}

    if not isinstance(llm_cfg, dict) or not isinstance(models_tbl, dict):
        raise ModelPolicyError("models.yaml must define 'llm' and 'models' sections")

    specs: dict[str, ModelSpec] = {}
    for mid, meta in models_tbl.items():
        if not isinstance(meta, dict):
            raise ModelPolicyError(f"Model entry {mid!r} must be a mapping")
        reasoning = str(meta.get("reasoning") or "low").strip().lower()
        if reasoning not in REASONING_DOWNGRADE_ORDER:
            reasoning = "low"
        reasoning_mode = str(meta.get("reasoning_mode") or "effort").strip().lower()
        if reasoning_mode not in ("effort", "budget", "thinking_toggle", "none"):
            reasoning_mode = "effort"
        raw_budget = meta.get("reasoning_budget")
        reasoning_budget = int(raw_budget) if raw_budget is not None else None
        specs[str(mid)] = ModelSpec(
            id=str(mid),
            family=str(meta.get("family") or _derive_family(str(mid))).strip().lower(),
            context=int(meta.get("context") or 0),
            completion_cap=int(meta.get("completion_cap") or 0),
            max_tokens=int(meta.get("max_tokens") or 4096),
            reasoning=reasoning,
            structured_output=bool(meta.get("structured_output", False)),
            json_schema_strict=bool(meta.get("json_schema_strict", False)),
            reasoning_mode=reasoning_mode,
            reasoning_budget=reasoning_budget,
        )

    analyzer_node = llm_cfg.get("analyzer") or {}
    drafter_node = llm_cfg.get("drafter") or {}
    critic_node = llm_cfg.get("critic") or {}

    analyzer_chain = tuple(str(x).strip() for x in (analyzer_node.get("chain") or []) if str(x).strip())
    if not analyzer_chain and analyzer_node.get("id"):
        analyzer_chain = (str(analyzer_node["id"]).strip(),)

    drafter_chain = tuple(str(x).strip() for x in (drafter_node.get("chain") or []) if str(x).strip())
    if not drafter_chain and drafter_node.get("id"):
        drafter_chain = (str(drafter_node["id"]).strip(),)

    critic_id = str(critic_node.get("id") or "").strip()

    if not analyzer_chain:
        raise ModelPolicyError("llm.analyzer.chain must contain at least one model")
    if not drafter_chain:
        raise ModelPolicyError("llm.drafter.chain must contain at least one model")
    if not critic_id:
        raise ModelPolicyError("llm.critic.id must be configured")

    for mid in (*analyzer_chain, *drafter_chain, critic_id):
        if mid not in specs:
            raise ModelPolicyError(
                f"Model {mid!r} referenced in role chain is missing from 'models' metadata table"
            )

    critic_family = specs[critic_id].family
    analyzer_primary_family = specs[analyzer_chain[0]].family
    drafter_primary_family = specs[drafter_chain[0]].family

    if analyzer_primary_family == critic_family:
        raise ModelPolicyError(
            f"Primary analyzer {analyzer_chain[0]!r} (family {analyzer_primary_family!r}) "
            f"must differ from critic {critic_id!r} (family {critic_family!r})"
        )
    if drafter_primary_family == critic_family:
        raise ModelPolicyError(
            f"Primary drafter {drafter_chain[0]!r} (family {drafter_primary_family!r}) "
            f"must differ from critic {critic_id!r} (family {critic_family!r})"
        )

    return ModelsConfig(
        analyzer_chain=analyzer_chain,
        drafter_chain=drafter_chain,
        critic_id=critic_id,
        critic_family=critic_family,
        specs=specs,
        retrieval_embed=str(retrieval_cfg.get("embed") or "nvidia/nemotron-3.5-embed-8b"),
        retrieval_rerank=str(retrieval_cfg.get("rerank") or "nvidia/nemotron-3.5-rerank-8b"),
    )


def _initial_format_mode(spec: ModelSpec, has_schema: bool) -> str:
    if has_schema and spec.json_schema_strict:
        return "json_schema_strict"
    if spec.structured_output:
        return "json_object"
    return "plain_text"


def _next_format_mode(current: str) -> str | None:
    if current == "json_schema_strict":
        return "json_object"
    if current == "json_object":
        return "plain_text"
    return None


def _next_reasoning_level(current: str) -> str | None:
    if current == "high":
        return "low"
    if current == "low":
        return "none"
    return None


def _initial_reasoning_param(spec: ModelSpec) -> tuple[str | None, int | None]:
    """Select the empirically verified NIM reasoning parameter protocol for spec."""
    mode = getattr(spec, "reasoning_mode", "effort")
    if spec.reasoning == "none" or mode == "none":
        return None, None
    if mode == "budget":
        default_budget = 512 if spec.reasoning == "low" else 2048
        return "reasoning_budget", spec.reasoning_budget or default_budget
    if mode == "thinking_toggle":
        return "chat_template_kwargs", None
    if spec.reasoning in ("low", "medium", "high"):
        return "reasoning_effort", None
    return None, None


class ModelRouter:
    """Smart NIM router with cooldown circuit breaker, congestion retries, fallback & format/reasoning downgrade."""

    def __init__(
        self,
        config: ModelsConfig | None = None,
        *,
        models_path: Path = DEFAULT_MODELS_PATH,
        limiter: NimLimiter | None = None,
        transport: httpx.BaseTransport | None = None,
        endpoint: str = NVIDIA_CHAT_URL,
        timeout_seconds: float = DEFAULT_CHAT_TIMEOUT_SECONDS,
        congestion_threshold: int = 2,
        rate_limit_delays: tuple[tuple[float, float], ...] = ((2.0, 2.5), (5.0, 5.5)),
        transport_retry_delays: tuple[tuple[float, float], ...] = ((1.0, 2.0), (2.5, 4.0)),
        congestion_retry_delays: tuple[tuple[float, float], ...] = ((1.5, 2.5), (4.0, 6.0)),
        breaker_cooldown_seconds: float = DEFAULT_BREAKER_COOLDOWN_SECONDS,
        max_breaker_cooldown_seconds: float = DEFAULT_MAX_BREAKER_COOLDOWN_SECONDS,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.config = config or load_models_config(models_path)
        self.limiter = limiter or NimLimiter()
        self.transport = transport
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.congestion_threshold = max(1, int(congestion_threshold))
        self.rate_limit_delays = rate_limit_delays
        self.transport_retry_delays = transport_retry_delays
        self.congestion_retry_delays = congestion_retry_delays
        self.breaker_cooldown_seconds = max(0.0, float(breaker_cooldown_seconds))
        self.max_breaker_cooldown_seconds = max(
            self.breaker_cooldown_seconds, float(max_breaker_cooldown_seconds)
        )
        self._clock = clock_fn or time.monotonic
        self._sleep = sleep_fn or time.sleep

        # Time-windowed half-open circuit-breaker tracking
        self.congestion_counts: dict[str, int] = {}
        self._degraded_until: dict[str, float] = {}
        self._trip_counts: dict[str, int] = {}
        self._permanent_missing: set[str] = set()

    @property
    def degraded_models(self) -> set[str]:
        """Return model IDs currently inside an active circuit-breaker cooldown window."""
        now = self._clock()
        return {mid for mid, until in self._degraded_until.items() if now < until}

    def reset_cycle_health(self) -> None:
        """Clear congestion counters, cooldown windows, and degraded flags for a fresh cycle."""
        self.congestion_counts.clear()
        self._degraded_until.clear()
        self._trip_counts.clear()
        self._permanent_missing.clear()

    def export_health(self) -> dict[str, Any]:
        """Snapshot active congestion counters and remaining cooldown seconds for stage handoff."""
        now = self._clock()
        return {
            "congestion_counts": {k: int(v) for k, v in self.congestion_counts.items()},
            "degraded_remaining_sec": {
                k: round(until - now, 3)
                for k, until in self._degraded_until.items()
                if until > now
            },
            "trip_counts": {k: int(v) for k, v in self._trip_counts.items()},
            "permanent_missing": sorted(self._permanent_missing),
        }

    def import_health(self, state: dict[str, Any] | None) -> None:
        """Restore previously captured ModelRouter congestion and cooldown state."""
        if not isinstance(state, dict):
            return
        now = self._clock()
        for k, v in (state.get("congestion_counts") or {}).items():
            self.congestion_counts[str(k)] = int(v)
        for k, rem in (state.get("degraded_remaining_sec") or {}).items():
            rem_f = float(rem)
            if rem_f > 0:
                self._degraded_until[str(k)] = now + rem_f
        for k, v in (state.get("trip_counts") or {}).items():
            self._trip_counts[str(k)] = int(v)
        for k in state.get("permanent_missing") or []:
            self._permanent_missing.add(str(k))

    def is_degraded(self, model_id: str) -> bool:
        """Return True if model_id is currently within its circuit-breaker cooldown window."""
        return self._clock() < self._degraded_until.get(model_id, 0.0)

    def _record_success(self, model_id: str) -> None:
        """Restore model_id to full health after an HTTP 200 completion."""
        self.congestion_counts.pop(model_id, None)
        self._degraded_until.pop(model_id, None)
        self._trip_counts.pop(model_id, None)
        self._permanent_missing.discard(model_id)

    def _record_congestion(
        self, model_id: str, *, weight: int = 1, permanent: bool = False
    ) -> bool:
        new_count = self.congestion_counts.get(model_id, 0) + max(1, int(weight))
        self.congestion_counts[model_id] = new_count
        if permanent:
            self._permanent_missing.add(model_id)
        tripped = new_count >= self.congestion_threshold
        if tripped:
            trips = self._trip_counts.get(model_id, 0) + 1
            self._trip_counts[model_id] = trips
            cooldown = min(
                self.max_breaker_cooldown_seconds,
                self.breaker_cooldown_seconds * (2 ** (trips - 1)),
            )
            self._degraded_until[model_id] = self._clock() + cooldown
            # Half-open readiness: next error after cooldown re-trips immediately; 1 success clears all.
            self.congestion_counts[model_id] = max(0, self.congestion_threshold - 1)
        return tripped

    def _compute_jittered_delay(
        self,
        retry_idx: int,
        delays: tuple[tuple[float, float], ...],
        retry_after_header: str | None = None,
        *,
        max_wait_s: float = 15.0,
    ) -> float:
        parsed_ra = parse_retry_after(retry_after_header, max_wait_s=max_wait_s)
        if parsed_ra is not None:
            return parsed_ra
        if not delays:
            return 0.0
        lo, hi = delays[min(retry_idx, len(delays) - 1)]
        return random.uniform(lo, hi)

    def _build_payload(
        self,
        spec: ModelSpec,
        messages: Sequence[dict[str, str]],
        *,
        format_mode: str,
        schema: dict[str, Any] | None,
        schema_name: str,
        max_tokens: int,
        temperature: float,
        reasoning_param_kind: str | None,
        reasoning_level: str,
        reasoning_budget: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": spec.id,
            "messages": [dict(m) for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if format_mode == "json_schema_strict" and schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            }
        elif format_mode == "json_object":
            payload["response_format"] = {"type": "json_object"}

        if reasoning_param_kind == "reasoning_budget" and reasoning_budget is not None:
            payload["reasoning_budget"] = reasoning_budget
        elif reasoning_param_kind == "reasoning_effort":
            payload["reasoning_effort"] = reasoning_level
        elif reasoning_param_kind == "chat_template_kwargs":
            payload["chat_template_kwargs"] = {"enable_thinking": reasoning_level != "none"}

        return payload

    def _attempt_single_model(
        self,
        conn: sqlite3.Connection,
        client: httpx.Client,
        headers: dict[str, str],
        spec: ModelSpec,
        messages: Sequence[dict[str, str]],
        *,
        schema: dict[str, Any] | None,
        schema_name: str,
        temperature: float,
        primary_model: str,
        attempts_log: list[dict[str, Any]],
        allow_fallback: bool = True,
        allow_inline_congestion_retry: bool = False,
    ) -> tuple[RouterResponse | None, str]:
        """Execute one model with same-model 400/422 format downgrade, reasoning step-down & transient retries.

        Returns (RouterResponse, "ok") on success, or (None, "transient" | "permanent") on failover.
        """
        format_mode = _initial_format_mode(spec, has_schema=(schema is not None))
        reasoning_level = spec.reasoning
        reasoning_param_kind, cur_reasoning_budget = _initial_reasoning_param(spec)
        cap = spec.completion_cap if spec.completion_cap > 0 else 16384
        cur_max_tokens = spec.max_tokens if spec.max_tokens > 0 else 4096
        congestion_retry_idx = 0
        rate_retry_idx = 0
        transport_retry_idx = 0

        while True:
            payload = self._build_payload(
                spec,
                messages,
                format_mode=format_mode,
                schema=schema,
                schema_name=schema_name,
                max_tokens=cur_max_tokens,
                temperature=temperature,
                reasoning_param_kind=reasoning_param_kind,
                reasoning_level=reasoning_level,
                reasoning_budget=cur_reasoning_budget,
            )

            self.limiter.acquire(conn)
            try:
                resp = client.post(self.endpoint, headers=headers, json=payload)
            except (httpx.TimeoutException, httpx.ConnectError, httpx.TransportError) as exc:
                is_fast_blip = isinstance(
                    exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError)
                )
                if allow_inline_congestion_retry or not allow_fallback:
                    max_transport_retries = len(self.transport_retry_delays)
                elif is_fast_blip:
                    max_transport_retries = min(1, len(self.transport_retry_delays))
                else:
                    max_transport_retries = 0
                if transport_retry_idx < max_transport_retries:
                    delay = self._compute_jittered_delay(
                        transport_retry_idx, self.transport_retry_delays
                    )
                    attempts_log.append(
                        {
                            "model": spec.id,
                            "status": type(exc).__name__,
                            "action": "same_model_retry_transport",
                            "delay_s": round(delay, 3),
                        }
                    )
                    logger.warning(
                        "Model %s hit transient %s; retrying on same model in %.2fs",
                        spec.id,
                        type(exc).__name__,
                        delay,
                    )
                    transport_retry_idx += 1
                    self._sleep(delay)
                    continue

                tripped = self._record_congestion(spec.id, weight=1, permanent=False)
                attempts_log.append(
                    {
                        "model": spec.id,
                        "status": type(exc).__name__,
                        "action": "fallback_congestion",
                        "breaker_tripped": tripped,
                    }
                )
                logger.warning(
                    "Model %s hit %s; tripping=%s -> falling back",
                    spec.id,
                    type(exc).__name__,
                    tripped,
                )
                return None, "transient"

            self.limiter.record_call(conn, "llm")
            status = resp.status_code

            if status == 402:
                attempts_log.append({"model": spec.id, "status": 402, "action": "abort_quota"})
                raise QuotaExhaustedError("NVIDIA NIM HTTP 402: payment or quota exhausted")

            if status in (401, 403):
                attempts_log.append({"model": spec.id, "status": status, "action": "abort_auth"})
                raise NimAuthError(f"NVIDIA NIM HTTP {status}: authentication/authorization failed")

            if status == 404:
                tripped = self._record_congestion(
                    spec.id, weight=self.congestion_threshold, permanent=True
                )
                attempts_log.append(
                    {
                        "model": spec.id,
                        "status": 404,
                        "action": "fallback_endpoint_not_found",
                        "breaker_tripped": tripped,
                    }
                )
                logger.warning(
                    "Model %s returned HTTP 404 (not found); tripping breaker=%s -> falling back",
                    spec.id,
                    tripped,
                )
                return None, "permanent"

            if status in TRANSIENT_HTTP_CONGESTION_CODES:
                retry_after = resp.headers.get("Retry-After")
                if allow_inline_congestion_retry and congestion_retry_idx < len(
                    self.congestion_retry_delays
                ):
                    delay = self._compute_jittered_delay(
                        congestion_retry_idx, self.congestion_retry_delays, retry_after
                    )
                    attempts_log.append(
                        {
                            "model": spec.id,
                            "status": status,
                            "action": "same_model_retry_congestion",
                            "delay_s": round(delay, 3),
                        }
                    )
                    logger.warning(
                        "Model %s returned HTTP %d; retrying same model in %.2fs",
                        spec.id,
                        status,
                        delay,
                    )
                    congestion_retry_idx += 1
                    self._sleep(delay)
                    continue

                tripped = self._record_congestion(spec.id, weight=1, permanent=False)
                attempts_log.append(
                    {
                        "model": spec.id,
                        "status": status,
                        "action": "fallback_congestion",
                        "breaker_tripped": tripped,
                    }
                )
                logger.warning(
                    "Model %s returned HTTP %d; breaker_tripped=%s -> falling back",
                    spec.id,
                    status,
                    tripped,
                )
                return None, "transient"

            if status == 429:
                retry_after = resp.headers.get("Retry-After")
                parsed_ra = parse_retry_after(retry_after, max_wait_s=60.0)
                prefer_fast_failover = (
                    not allow_inline_congestion_retry
                    and parsed_ra is not None
                    and parsed_ra > 6.0
                )
                if not prefer_fast_failover and rate_retry_idx < len(self.rate_limit_delays):
                    delay = self._compute_jittered_delay(
                        rate_retry_idx, self.rate_limit_delays, retry_after
                    )
                    attempts_log.append(
                        {
                            "model": spec.id,
                            "status": 429,
                            "action": "same_model_retry_429",
                            "delay_s": round(delay, 3),
                        }
                    )
                    rate_retry_idx += 1
                    self._sleep(delay)
                    continue

                weight = 1 if prefer_fast_failover else self.congestion_threshold
                tripped = self._record_congestion(spec.id, weight=weight, permanent=False)
                attempts_log.append(
                    {
                        "model": spec.id,
                        "status": 429,
                        "action": "fallback_persistent_429",
                        "breaker_tripped": tripped,
                    }
                )
                logger.warning(
                    "Model %s hit persistent HTTP 429; breaker_tripped=%s -> falling back",
                    spec.id,
                    tripped,
                )
                return None, "transient"

            if status in (400, 422):
                body_low = (resp.text or "").lower()
                if reasoning_param_kind is not None and (
                    "reasoning" in body_low
                    or "chat_template_kwargs" in body_low
                    or "extra" in body_low
                    or "unknown" in body_low
                    or "unsupported" in body_low
                ):
                    attempts_log.append(
                        {
                            "model": spec.id,
                            "status": status,
                            "action": "same_model_strip_reasoning_param",
                            "param": reasoning_param_kind,
                        }
                    )
                    reasoning_param_kind = None
                    cur_reasoning_budget = None
                    continue

                next_fmt = _next_format_mode(format_mode)
                if next_fmt is not None:
                    attempts_log.append(
                        {
                            "model": spec.id,
                            "status": status,
                            "action": "same_model_downgrade_format",
                            "from_format": format_mode,
                            "to_format": next_fmt,
                        }
                    )
                    format_mode = next_fmt
                    continue

                attempts_log.append(
                    {
                        "model": spec.id,
                        "status": status,
                        "action": "abort_invalid_request_no_fallback",
                    }
                )
                raise InvalidModelRequestError(
                    f"Model {spec.id} rejected request with HTTP {status} in {format_mode}: {resp.text[:250]}"
                )

            if status != 200:
                tripped = self._record_congestion(spec.id, weight=1, permanent=False)
                attempts_log.append(
                    {
                        "model": spec.id,
                        "status": status,
                        "action": "fallback_unexpected_status",
                        "breaker_tripped": tripped,
                    }
                )
                return None, "transient"

            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            finish_reason = choice.get("finish_reason")
            msg = choice.get("message") or {}
            content = msg.get("content")
            reasoning_content = msg.get("reasoning_content")
            content_str = str(content) if content is not None else ""

            if finish_reason == "length" or not content_str.strip():
                next_reason = _next_reasoning_level(reasoning_level)
                can_grow_tokens = cur_max_tokens < cap
                if next_reason is not None:
                    reasoning_level = next_reason
                    if next_reason == "none":
                        reasoning_param_kind = "chat_template_kwargs"
                        cur_reasoning_budget = None
                    elif spec.reasoning_mode == "budget":
                        reasoning_param_kind = "reasoning_budget"
                        cur_reasoning_budget = max(256, (cur_reasoning_budget or 1024) // 2)
                    elif spec.reasoning_mode == "thinking_toggle":
                        reasoning_param_kind = "chat_template_kwargs"
                        cur_reasoning_budget = None
                    else:
                        reasoning_param_kind = "reasoning_effort"
                        cur_reasoning_budget = None
                    if can_grow_tokens:
                        cur_max_tokens = min(cap, max(cur_max_tokens * 2, 4096))
                    attempts_log.append(
                        {
                            "model": spec.id,
                            "status": 200,
                            "finish_reason": finish_reason,
                            "empty_content": not content_str.strip(),
                            "action": "same_model_lower_reasoning",
                            "to_reasoning": reasoning_level,
                            "max_tokens": cur_max_tokens,
                        }
                    )
                    continue
                if can_grow_tokens:
                    cur_max_tokens = cap
                    reasoning_param_kind = None
                    cur_reasoning_budget = None
                    attempts_log.append(
                        {
                            "model": spec.id,
                            "status": 200,
                            "finish_reason": finish_reason,
                            "action": "same_model_raise_max_tokens_to_cap",
                            "max_tokens": cur_max_tokens,
                        }
                    )
                    continue

            self._record_success(spec.id)
            attempts_log.append(
                {
                    "model": spec.id,
                    "status": 200,
                    "finish_reason": finish_reason,
                    "format_used": format_mode,
                    "reasoning_used": reasoning_level,
                    "action": "success",
                }
            )
            return (
                RouterResponse(
                    content=content_str,
                    reasoning_content=str(reasoning_content) if reasoning_content is not None else None,
                    finish_reason=str(finish_reason) if finish_reason is not None else None,
                    model_used=spec.id,
                    primary_model=primary_model,
                    fallback_used=(spec.id != primary_model),
                    same_family_degraded=(spec.family == self.config.critic_family),
                    format_used=format_mode,
                    reasoning_used=reasoning_level,
                    usage=dict(data.get("usage") or {}),
                    attempts=attempts_log,
                ),
                "ok",
            )

    def invoke_role(
        self,
        conn: sqlite3.Connection,
        role: str,
        messages: Sequence[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        temperature: float = 0.0,
        pinned_model: str | None = None,
        allow_fallback: bool = True,
    ) -> RouterResponse:
        """Route a chat completion with half-open cooldown breaker, fast failover & recovery waves."""
        chain = self.config.chain_for_role(role)
        primary_model = chain[0]
        if pinned_model is not None:
            ordered_ids = [pinned_model]
            if allow_fallback:
                ordered_ids.extend(m for m in chain if m != pinned_model)
        else:
            ordered_ids = list(chain)

        active_candidates = [m for m in ordered_ids if not self.is_degraded(m)]
        cooling_candidates = [m for m in ordered_ids if self.is_degraded(m)]
        recoverable_cooling = sorted(
            (m for m in cooling_candidates if m not in self._permanent_missing),
            key=lambda mid: self._degraded_until.get(mid, 0.0),
        )
        permanent_cooling = [m for m in cooling_candidates if m in self._permanent_missing]

        api_key = require_secret("NVIDIA_API_KEY")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        attempts_log: list[dict[str, Any]] = []
        now = self._clock()
        for sm in cooling_candidates:
            attempts_log.append(
                {
                    "model": sm,
                    "action": "skipped_circuit_breaker",
                    "cooldown_remaining_s": round(
                        max(0.0, self._degraded_until.get(sm, now) - now), 2
                    ),
                }
            )

        with httpx.Client(
            timeout=httpx.Timeout(self.timeout_seconds), transport=self.transport
        ) as client:
            transient_retry_pool: list[str] = []

            if active_candidates:
                multi_active = len(active_candidates) > 1
                inline_retry = not multi_active
                for mid in active_candidates:
                    spec = self.config.specs[mid]
                    res, outcome = self._attempt_single_model(
                        conn,
                        client,
                        headers,
                        spec,
                        messages,
                        schema=schema,
                        schema_name=schema_name,
                        temperature=temperature,
                        primary_model=primary_model,
                        attempts_log=attempts_log,
                        allow_fallback=allow_fallback,
                        allow_inline_congestion_retry=inline_retry,
                    )
                    if res is not None:
                        return res
                    if outcome == "transient":
                        transient_retry_pool.append(mid)
                    if not allow_fallback:
                        break

                if multi_active and (transient_retry_pool or (allow_fallback and recoverable_cooling)):
                    for wave_idx in range(len(self.congestion_retry_delays)):
                        wave_targets = list(transient_retry_pool)
                        if allow_fallback and wave_idx == len(self.congestion_retry_delays) - 1:
                            for mid in recoverable_cooling:
                                if mid not in wave_targets:
                                    wave_targets.append(mid)
                        if not wave_targets:
                            break
                        delay = self._compute_jittered_delay(wave_idx, self.congestion_retry_delays)
                        attempts_log.append(
                            {
                                "action": "recovery_wave_backoff",
                                "wave": wave_idx + 1,
                                "delay_s": round(delay, 3),
                                "targets": list(wave_targets),
                            }
                        )
                        logger.warning(
                            "All active models congested for role=%r; waiting %.2fs for wave %d (%s)",
                            role,
                            delay,
                            wave_idx + 1,
                            ", ".join(wave_targets),
                        )
                        self._sleep(delay)

                        next_pool: list[str] = []
                        for mid in wave_targets:
                            spec = self.config.specs[mid]
                            res, outcome = self._attempt_single_model(
                                conn,
                                client,
                                headers,
                                spec,
                                messages,
                                schema=schema,
                                schema_name=schema_name,
                                temperature=temperature,
                                primary_model=primary_model,
                                attempts_log=attempts_log,
                                allow_fallback=allow_fallback,
                                allow_inline_congestion_retry=False,
                            )
                            if res is not None:
                                return res
                            if outcome == "transient" and mid in transient_retry_pool:
                                next_pool.append(mid)
                        transient_retry_pool = next_pool

                elif not multi_active and allow_fallback and recoverable_cooling:
                    for mid in recoverable_cooling:
                        attempts_log.append({"model": mid, "action": "half_open_probe"})
                        res, _ = self._attempt_single_model(
                            conn,
                            client,
                            headers,
                            self.config.specs[mid],
                            messages,
                            schema=schema,
                            schema_name=schema_name,
                            temperature=temperature,
                            primary_model=primary_model,
                            attempts_log=attempts_log,
                            allow_fallback=allow_fallback,
                            allow_inline_congestion_retry=False,
                        )
                        if res is not None:
                            return res

            else:
                probe_targets = list(recoverable_cooling)
                if not probe_targets and not allow_fallback:
                    probe_targets = list(permanent_cooling)
                if probe_targets:
                    now = self._clock()
                    soonest_wait = max(
                        0.0,
                        min(self._degraded_until.get(mid, now) - now for mid in probe_targets),
                    )
                    probe_wait = min(soonest_wait, 5.0)
                    if probe_wait > 0:
                        attempts_log.append(
                            {
                                "action": "cooldown_probe_wait",
                                "delay_s": round(probe_wait, 3),
                                "targets": list(probe_targets),
                            }
                        )
                        self._sleep(probe_wait)
                    inline_probe = len(probe_targets) == 1 and not allow_fallback
                    for mid in probe_targets:
                        attempts_log.append({"model": mid, "action": "half_open_probe"})
                        res, _ = self._attempt_single_model(
                            conn,
                            client,
                            headers,
                            self.config.specs[mid],
                            messages,
                            schema=schema,
                            schema_name=schema_name,
                            temperature=temperature,
                            primary_model=primary_model,
                            attempts_log=attempts_log,
                            allow_fallback=allow_fallback,
                            allow_inline_congestion_retry=inline_probe,
                        )
                        if res is not None:
                            return res

        raise UpstreamUnavailableError(
            f"All attempted models failed with congestion for role={role!r}: {attempts_log!r}"
        )

    def complete_json(
        self,
        conn: sqlite3.Connection,
        role: str,
        messages: Sequence[dict[str, str]],
        *,
        schema: dict[str, Any],
        schema_name: str = "response",
        temperature: float = 0.0,
        allow_semantic_retry: bool = True,
        pinned_model: str | None = None,
        allow_fallback: bool = True,
    ) -> JsonCompletionResult:
        """Call invoke_role, validate JSON strictly, and prefer the same model on 1 repair retry."""
        resp = self.invoke_role(
            conn,
            role,
            messages,
            schema=schema,
            schema_name=schema_name,
            temperature=temperature,
            pinned_model=pinned_model,
            allow_fallback=allow_fallback,
        )
        parsed, violations = parse_and_validate_json(resp.content, schema)
        if parsed is not None:
            return JsonCompletionResult(parsed=parsed, violations=[], response=resp, retry_used=False)

        if not allow_semantic_retry:
            return JsonCompletionResult(
                parsed=None, violations=violations, response=resp, retry_used=False
            )

        repair_prompt = (
            "Your previous response failed strict JSON / schema validation.\n"
            f"Violations:\n- " + "\n- ".join(violations[:12]) + "\n\n"
            f"Previous output:\n{resp.content[:1500]}\n\n"
            "Return ONLY a valid JSON object strictly matching the required schema. Do not include markdown fences or commentary."
        )
        retry_messages = [*messages, {"role": "assistant", "content": resp.content}, {"role": "user", "content": repair_prompt}]

        # Prefer resp.model_used first for semantic coherence, while still allowing
        # infrastructure failover if allow_fallback=True and that model hits congestion.
        retry_resp = self.invoke_role(
            conn,
            role,
            retry_messages,
            schema=schema,
            schema_name=schema_name,
            temperature=temperature,
            pinned_model=resp.model_used,
            allow_fallback=allow_fallback,
        )
        retry_resp.attempts = [*resp.attempts, *retry_resp.attempts]
        retry_resp.primary_model = resp.primary_model
        retry_resp.fallback_used = resp.fallback_used or (
            retry_resp.model_used != resp.primary_model
        )
        retry_resp.same_family_degraded = resp.same_family_degraded or retry_resp.same_family_degraded
        retry_parsed, retry_violations = parse_and_validate_json(retry_resp.content, schema)
        return JsonCompletionResult(
            parsed=retry_parsed,
            violations=retry_violations,
            response=retry_resp,
            retry_used=True,
        )
