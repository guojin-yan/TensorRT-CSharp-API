"""Version 1 canonical JSON and bounded export contract (development tooling only)."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from typing import Any

WRAPPER_VERSION = "1.0.0-dev.1"
UPSTREAM_VERSION = "8.4.120"
UPSTREAM_COMMIT = "b103ba8d0944bfd8de69bfded9778ac5daadd956"
TASKS = ("detect", "segment", "semantic", "depth", "classify", "pose", "obb")
LIMITS = {
    "maxOnnxBytes": 536870912,
    "maxMetadataValueBytes": 1048576,
    "maxContractBytes": 1048576,
    "maxGraphNodes": 100000,
    "maxInitializers": 100000,
    "maxInputs": 8,
    "maxOutputs": 16,
    "maxMetadataKeys": 128,
    "maxOpsetImports": 8,
    "maxTensorNameBytes": 512,
    "maxRank": 8,
    "maxDimension": 1048576,
    "maxTensorElements": 1073741824,
    "maxSourceHeight": 2048,
    "maxSourceWidth": 2048,
    "maxDetCapacity": 300,
    "maxTopKCapacity": 1000,
    "maxClassCount": 65536,
    "maxKeypointCount": 1024,
    "maxInputBytes": 12582912,
    "maxDeviceOutputBytes": 536870912,
    "maxHostResultBytes": 536870912,
}


def _pairs(values: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in values:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json(text: str) -> Any:
    if len(text.encode("utf-8")) > LIMITS["maxContractBytes"]:
        raise ValueError("Contract JSON exceeds byte budget")
    return json.loads(text, object_pairs_hook=_pairs, parse_float=Decimal,
                      parse_int=Decimal,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def _string(value: str) -> str:
    # Reject unpaired surrogates; key order matches .NET StringComparer.Ordinal.
    value.encode("utf-8", errors="strict")
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _number(value: Decimal) -> str:
    if not value.is_finite() or abs(value.adjusted()) > 1024 or len(value.as_tuple().digits) > 1024:
        raise ValueError("Non-finite or oversized JSON number")
    if not value:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def canonical_json(value: Any) -> bytes:
    def visit(item: Any, depth: int = 0) -> str:
        if depth > 32:
            raise ValueError("Contract JSON nesting exceeds 32")
        if item is None:
            return "null"
        if isinstance(item, bool):
            return "true" if item else "false"
        if isinstance(item, str):
            return _string(item)
        if isinstance(item, (int, float, Decimal)):
            return _number(Decimal(str(item)))
        if isinstance(item, list):
            return "[" + ",".join(visit(x, depth + 1) for x in item) + "]"
        if isinstance(item, dict):
            if not all(isinstance(key, str) for key in item):
                raise ValueError("JSON object key must be a string")
            keys = sorted(item, key=lambda key: key.encode("utf-16-be"))
            return "{" + ",".join(_string(key) + ":" + visit(item[key], depth + 1) for key in keys) + "}"
        raise ValueError(f"Unsupported JSON value: {type(item)}")

    result = visit(value).encode("utf-8")
    if len(result) > LIMITS["maxContractBytes"]:
        raise ValueError("Canonical contract exceeds byte budget")
    return result


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()
