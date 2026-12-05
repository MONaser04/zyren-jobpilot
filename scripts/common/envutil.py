"""Silent environment variable loader with /workspace/.env fallback."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

DEFAULT_ENV_PATH: Final[Path] = Path("/workspace/.env")


def _parse_env_file(env_path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines from a dotenv file without mutating os.environ."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()
        if key:
            values[key] = val
    return values


GEMINI_SECRET_NAMES: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "Gemini_API_KEY",
    "GOOGLE_API_KEY",
)


def _lookup_case_insensitive(mapping: dict[str, str] | os._Environ[str], name: str) -> str | None:
    """Case-insensitive lookup fallback preserving exact-match priority elsewhere."""
    target = name.casefold()
    for key, val in mapping.items():
        if key.casefold() == target and val and val.strip():
            return val.strip()
    return None


def get_secret(
    name: str,
    *,
    env_path: Path = DEFAULT_ENV_PATH,
    default: str | None = None,
) -> str | None:
    """Return secret from process env first, falling back to /workspace/.env (exact then case-insensitive)."""
    env_val = os.environ.get(name)
    if env_val and env_val.strip():
        return env_val.strip()
    parsed = _parse_env_file(env_path)
    val = parsed.get(name)
    if val and val.strip():
        return val.strip()
    ci_env = _lookup_case_insensitive(os.environ, name)
    if ci_env:
        return ci_env
    ci_file = _lookup_case_insensitive(parsed, name)
    if ci_file:
        return ci_file
    return default


def require_secret(name: str, *, env_path: Path = DEFAULT_ENV_PATH) -> str:
    """Return a non-empty secret or raise RuntimeError without exposing secret text."""
    val = get_secret(name, env_path=env_path)
    if not val:
        raise RuntimeError(f"Required configuration secret {name!r} is missing or empty")
    return val


def get_gemini_api_key(
    *,
    env_path: Path = DEFAULT_ENV_PATH,
    default: str | None = None,
) -> str | None:
    """Resolve Google Gemini API key across canonical and mixed-case variable names."""
    for candidate in GEMINI_SECRET_NAMES:
        val = get_secret(candidate, env_path=env_path)
        if val:
            return val
    return default


def require_gemini_api_key(*, env_path: Path = DEFAULT_ENV_PATH) -> str:
    """Return a non-empty Google Gemini API key or raise RuntimeError safely."""
    val = get_gemini_api_key(env_path=env_path)
    if not val:
        raise RuntimeError(
            "Required Google Gemini API key is missing or empty "
            "(checked GEMINI_API_KEY, Gemini_API_KEY, GOOGLE_API_KEY)"
        )
    return val
