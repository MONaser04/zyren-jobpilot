"""Markdown fence stripping, JSON extraction, and strict JSON-Schema subset validation."""

from __future__ import annotations

import json
import re
from typing import Any, Final

_FENCE_BLOCK_RE: Final[re.Pattern[str]] = re.compile(
    r"```(?:json|JSON)?\s*\n?(.*?)\n?\s*```",
    flags=re.DOTALL,
)


class JsonParseError(ValueError):
    """Raised when raw LLM text cannot be parsed into a JSON value."""


def strip_markdown_fences(raw: str) -> str:
    """Strip markdown ```json / ``` code fences from an LLM response."""
    if not raw:
        return ""
    stripped = raw.strip()
    if stripped.startswith("```"):
        m = _FENCE_BLOCK_RE.fullmatch(stripped)
        if m:
            return m.group(1).strip()
        lines = stripped.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    m = _FENCE_BLOCK_RE.search(stripped)
    if m:
        return m.group(1).strip()
    return stripped


def _extract_balanced_json_object(text: str) -> str | None:
    """Locate the first balanced top-level {...} substring honoring JSON strings."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def extract_json_object(raw: str) -> dict[str, Any]:
    """Parse raw model output into a JSON object, stripping markdown fences first."""
    if not raw or not raw.strip():
        raise JsonParseError("Empty response content (no JSON payload)")

    cleaned = strip_markdown_fences(raw)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as first_err:
        candidate = _extract_balanced_json_object(cleaned)
        if candidate is None:
            raise JsonParseError(
                f"Malformed JSON: {first_err.msg} at line {first_err.lineno}, col {first_err.colno}"
            ) from first_err
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as second_err:
            raise JsonParseError(
                f"Malformed JSON: {second_err.msg} at line {second_err.lineno}, col {second_err.colno}"
            ) from second_err

    if not isinstance(parsed, dict):
        raise JsonParseError(
            f"Expected JSON object at root, got {type(parsed).__name__}"
        )
    return parsed


def _matches_type(value: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return value is None
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def validate_against_schema(
    data: Any,
    schema: dict[str, Any],
    *,
    path: str = "$",
) -> list[str]:
    """Validate parsed JSON data against a strict JSON-Schema subset, returning all violations."""
    violations: list[str] = []

    expected_type = schema.get("type")
    if expected_type is not None:
        allowed_types = (
            [expected_type] if isinstance(expected_type, str) else list(expected_type)
        )
        if not any(_matches_type(data, t) for t in allowed_types):
            violations.append(
                f"{path}: expected type {allowed_types!r}, got {type(data).__name__}"
            )
            return violations

    if "enum" in schema and data not in schema["enum"]:
        violations.append(
            f"{path}: value {data!r} is not in allowed enum {schema['enum']!r}"
        )

    if isinstance(data, str):
        min_len = schema.get("minLength")
        max_len = schema.get("maxLength")
        if min_len is not None and len(data) < int(min_len):
            violations.append(
                f"{path}: string length {len(data)} < minLength {min_len}"
            )
        if max_len is not None and len(data) > int(max_len):
            violations.append(
                f"{path}: string length {len(data)} > maxLength {max_len}"
            )

    if isinstance(data, dict):
        properties = schema.get("properties") or {}
        required = schema.get("required") or []
        for req_key in required:
            if req_key not in data:
                violations.append(f"{path}.{req_key}: missing required field")

        if schema.get("additionalProperties") is False:
            extra_keys = sorted(set(data.keys()) - set(properties.keys()))
            for ek in extra_keys:
                violations.append(f"{path}.{ek}: unexpected additional property")

        for key, prop_schema in properties.items():
            if key in data and isinstance(prop_schema, dict):
                violations.extend(
                    validate_against_schema(
                        data[key], prop_schema, path=f"{path}.{key}"
                    )
                )

    if isinstance(data, list):
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if min_items is not None and len(data) < int(min_items):
            violations.append(
                f"{path}: array length {len(data)} < minItems {min_items}"
            )
        if max_items is not None and len(data) > int(max_items):
            violations.append(
                f"{path}: array length {len(data)} > maxItems {max_items}"
            )
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(data):
                violations.extend(
                    validate_against_schema(
                        item, item_schema, path=f"{path}[{idx}]"
                    )
                )

    return violations


def parse_and_validate_json(
    raw: str,
    schema: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    """Strip fences, parse JSON object, and validate against schema; returns (obj, violations)."""
    try:
        obj = extract_json_object(raw)
    except JsonParseError as exc:
        return None, [str(exc)]

    violations = validate_against_schema(obj, schema)
    if violations:
        return None, violations
    return obj, []
