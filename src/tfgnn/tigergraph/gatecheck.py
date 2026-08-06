"""Generic hard-gate checking over any query response.

The GSQL layer states its own invariants by *naming* them: roughly 75 printed
keys end in `_MUST_BE_ZERO`, and a handful assert equality as `X_MUST_EQUAL_Y`.
That naming convention is the contract, so this checker walks the response and
enforces it structurally rather than carrying a hand-maintained list of gate
names.

Why generic rather than enumerated: the previous pipeline kept an explicit gate
vocabulary in Python, and every GSQL change that added a gate left the Python
side silently not checking it. A convention the database already follows cannot
drift out of step with a reader that only knows the convention.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

ZERO_SUFFIX = "_MUST_BE_ZERO"
EQUAL_MARKER = "_MUST_EQUAL_"


class GateFailure(RuntimeError):
    """One or more hard gates reported a non-zero value."""


def _walk(payload: Any) -> "list[tuple[str, Any]]":
    found: list[tuple[str, Any]] = []
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            name = str(key)
            if name.endswith(ZERO_SUFFIX) or EQUAL_MARKER in name:
                found.append((name, value))
            else:
                found.extend(_walk(value))
    elif isinstance(payload, list):
        for item in payload:
            found.extend(_walk(item))
    return found


def _is_violation(name: str, value: Any) -> bool:
    if isinstance(value, bool):
        # A gate printed as a BOOL means "the bad thing happened".
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, (list, dict)):
        return len(value) != 0
    if value is None:
        return False
    # A string gate is a violation unless it is an explicit zero.
    return str(value).strip() not in {"", "0", "0.0", "false", "False"}


def find_gates(response: Any) -> dict[str, Any]:
    """Every gate key in a response, violated or not."""
    return dict(_walk(response))


def check_gates(response: Any) -> dict[str, Any]:
    """Only the violated gates. Empty means the response passed."""
    return {
        name: value
        for name, value in _walk(response)
        if _is_violation(name, value)
    }


def assert_gates(response: Any, where: str) -> None:
    failures = check_gates(response)
    if failures:
        lines = "\n".join(f"  {k} = {v!r}" for k, v in sorted(failures.items()))
        raise GateFailure(f"{where}: {len(failures)} hard gate(s) non-zero:\n{lines}")
