"""Small strict YAML subset reader for course training configurations.

Supports mappings, block sequences, inline lists and scalar values used in
configs/training/*.yaml. Unknown or malformed fields are rejected by callers.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path


def _strip_comment(line: str):
    in_quote = None
    for index, char in enumerate(line):
        if char in ("'", '"'):
            in_quote = None if in_quote == char else (char if in_quote is None else in_quote)
        elif char == "#" and in_quote is None:
            return line[:index]
    return line


def _split_flow(text: str):
    parts, current, depth, quote = [], [], 0, None
    for char in text:
        if char in ("'", '"'):
            quote = None if quote == char else (char if quote is None else quote)
        elif quote is None and char in "[{":
            depth += 1
        elif quote is None and char in "]}":
            depth -= 1
        if char == "," and depth == 0 and quote is None:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if current or text.strip():
        parts.append("".join(current).strip())
    return [part for part in parts if part]


def _scalar(text: str):
    text = text.strip()
    if not text:
        return None
    if text.startswith("[") and text.endswith("]"):
        return [_scalar(part) for part in _split_flow(text[1:-1])]
    if text.startswith("{") and text.endswith("}"):
        result = {}
        for part in _split_flow(text[1:-1]):
            if ":" not in part:
                raise ValueError(f"Malformed flow mapping item: {part!r}")
            key, value = part.split(":", 1)
            result[key.strip()] = _scalar(value)
        return result
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1]
    lower = text.lower()
    if lower in ("true", "false"):
        return lower == "true"
    if lower in ("null", "none"):
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def parse_yaml_text(text: str):
    lines = []
    for raw in text.splitlines():
        cleaned = _strip_comment(raw).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        if "\t" in cleaned[:indent]:
            raise ValueError("Tabs are not allowed in YAML indentation")
        lines.append((indent, cleaned.strip()))

    def parse_block(index, indent):
        if index >= len(lines):
            return None, index
        if lines[index][1].startswith("- "):
            result = []
            while index < len(lines) and lines[index][0] == indent and lines[index][1].startswith("- "):
                item = lines[index][1][2:].strip()
                index += 1
                if not item:
                    if index < len(lines) and lines[index][0] > indent:
                        value, index = parse_block(index, lines[index][0])
                    else:
                        value = None
                    result.append(value)
                else:
                    if ":" in item and not item.startswith(("[", "{")):
                        key, rest = item.split(":", 1)
                        mapping = {key.strip(): _scalar(rest)}
                        if index < len(lines) and lines[index][0] > indent:
                            nested, index = parse_block(index, lines[index][0])
                            if isinstance(nested, dict):
                                mapping.update(nested)
                        result.append(mapping)
                    else:
                        result.append(_scalar(item))
            return result, index
        result = {}
        while index < len(lines) and lines[index][0] == indent:
            content = lines[index][1]
            if content.startswith("- "):
                break
            if ":" not in content:
                raise ValueError(f"Expected key: value, got {content!r}")
            key, rest = content.split(":", 1)
            key = key.strip()
            if not key or key in result:
                raise ValueError(f"Invalid or duplicate YAML key {key!r}")
            index += 1
            if rest.strip():
                result[key] = _scalar(rest)
            elif index < len(lines) and lines[index][0] > indent:
                value, index = parse_block(index, lines[index][0])
                result[key] = value
            else:
                result[key] = None
        return result, index

    if not lines:
        return {}
    result, index = parse_block(0, lines[0][0])
    if index != len(lines):
        raise ValueError("Malformed YAML indentation near " + repr(lines[index]))
    return result


def load_training_config(path):
    path = Path(path)
    data = path.read_bytes()
    return parse_yaml_text(data.decode("utf-8-sig")), {
        "path": str(path), "sha256": sha256(data).hexdigest(), "bytes": len(data),
    }


def validate_fields(config, *, consumed, metadata, required=()):
    if not isinstance(config, dict):
        raise ValueError("Training config must be a mapping")
    allowed = set(consumed) | set(metadata)
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError("Unsupported training config field(s): " + ", ".join(unknown))
    missing = sorted(set(required) - set(config))
    if missing:
        raise ValueError("Missing training config field(s): " + ", ".join(missing))
    return {"consumed_fields": sorted(set(config) & set(consumed)),
            "metadata_only_fields": sorted(set(config) & set(metadata))}
