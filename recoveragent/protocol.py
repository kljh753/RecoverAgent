"""One JSON object per model turn. No evaluation of model-supplied code."""

import json
from dataclasses import dataclass

SCHEMAS = {
    "search_order": {"customer": str},
    "get_order": {"order_id": str},
    "update_order": {"order_id": str, "version": int, "address": str},
    "verify_order": {"order_id": str, "address": str},
}

_TOOLS = """Operate on orders with tools. Return exactly ONE JSON object each turn.
Use {"name":"search_order","arguments":{"customer":"C123"}} with actual values.
search_order(customer: string) lists orders and items.
get_order(order_id: string) reads the address and current version.
update_order(order_id: string, version: integer, address: string) changes the address.
verify_order(order_id: string, address: string) checks the stored value.
"""
SYSTEM = _TOOLS + "Read tool results carefully. A matching verification ends the task. No prose or markdown."
STRICT_SYSTEM = _TOOLS + (
    "Read tool results carefully. Never write to unrequested orders. "
    "Verify each requested address after its final update. The task ends when all requested "
    "orders have been verified. No prose or markdown.")


@dataclass(frozen=True)
class Call:
    name: str
    arguments: dict


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key")
    return obj


def _reject_number(value):
    # None of the four schemas accepts floats, infinities or NaN.
    raise ValueError("Expected an integer")


def parse_call(text: str) -> Call:
    try:
        obj = json.loads(text, object_pairs_hook=_unique, parse_constant=_reject_number,
                         parse_float=_reject_number)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Expected one JSON call with unique keys") from exc
    if (not isinstance(obj, dict) or set(obj) != {"name", "arguments"}
            or not isinstance(obj["name"], str) or not isinstance(obj["arguments"], dict)):
        raise ValueError("Expected name (string) and arguments (object)")
    return Call(obj["name"], obj["arguments"])


def validate(call: Call) -> None:
    schema = SCHEMAS.get(call.name)
    if schema is None:
        raise ValueError("Unknown tool")
    if set(call.arguments) != set(schema):
        raise ValueError(f"Expected exactly: {', '.join(schema)}")
    for key, kind in schema.items():
        value = call.arguments[key]
        if type(value) is not kind:  # In Python, True would pass isinstance(..., int).
            raise ValueError(f"{key} must be {kind.__name__}")
        if kind is str and (not value.strip() or len(value) > 100 or not value.isprintable()):
            raise ValueError(f"Invalid {key} string")
        if kind is int and value < 1:
            raise ValueError(f"{key} must be positive")


def error(code: str, detail: str) -> dict:
    return {"ok": False, "error": code, "detail": detail}
