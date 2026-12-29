"""Antigravity (agy) transcript parser, excluding model thinking blocks."""

from __future__ import annotations

from collections.abc import Iterable
import json
import re
import sqlite3
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

from session_search.capture.parsers.base import (
    REDACTION_MARKER,
    classify_user_content,
    redact_sensitive_preview,
    redact_sensitive_text,
    strip_injected_context_text,
)
from session_search.core.records import Event, SessionRevision

_TRAILING_BLOCK_RE = re.compile(
    r"\s*<(?P<tag>ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)\b[^>]*>.*?</(?P=tag)>\s*\Z",
    flags=re.DOTALL,
)
_OUTER_USER_REQUEST_RE = re.compile(
    r"^\s*<USER_REQUEST>\r?\n?(.*)\r?\n?</USER_REQUEST>\s*\Z",
    flags=re.DOTALL,
)
_SENSITIVE_KEY_PATTERN = (
    r"(?:pass|authorization|[A-Za-z0-9_.-]*(?:"
    r"api[_-]?key|access[_-]?key|auth[_-]?token|refresh[_-]?token|"
    r"client[_-]?secret|private[_-]?key|password|passwd|secret|token))"
)
_SENSITIVE_KEY_RE = re.compile(rf"(?i)^{_SENSITIVE_KEY_PATTERN}$")
_JSON_SENSITIVE_PAIR_RE = re.compile(
    rf'(?i)(?P<prefix>"{_SENSITIVE_KEY_PATTERN}"\s*:\s*)'
    r'(?P<value>"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)'
)
_ENV_PLACEHOLDER_RE = re.compile(
    r"^(?:\$[A-Za-z_][A-Za-z0-9_]*|\$\{[A-Za-z_][A-Za-z0-9_]*(?::?[-+?][^}]*)?\}|"
    r"<[A-Za-z0-9_.-]+>|\[[A-Za-z0-9_.-]+\])$"
)
_SAFE_SECRET_VALUES = {
    "", "none", "null", "true", "false", "unknown", "example", "dummy",
    "changeme", "redacted", "[redacted]", "<redacted>",
}
_TOOL_TEXT_LIMIT = 12000
_MAX_STRUCTURED_DEPTH = 32
_SUMMARY_PAGE_SIZE = 256

EMPTY_AGY_METADATA = {
    "title": "",
    "project": "",
    "parent_conversation_id": None,
    "is_subagent": False,
}


def _empty_metadata() -> dict:
    return dict(EMPTY_AGY_METADATA)


def _reject_json_constant(token: str):
    raise ValueError(f"non-standard JSON constant: {token}")


def _extract_user_text(content: str) -> str:
    cleaned = content
    while True:
        updated = _TRAILING_BLOCK_RE.sub("", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    match = _OUTER_USER_REQUEST_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    return strip_injected_context_text(cleaned.strip()).strip()


def _decode_tool_arg(value):
    if isinstance(value, str):
        try:
            return json.loads(value, parse_constant=_reject_json_constant)
        except (ValueError, RecursionError):
            return value
    return value


def _is_safe_secret_placeholder(text: str) -> bool:
    stripped = text.strip()
    normalized = stripped.casefold()
    return (
        normalized in _SAFE_SECRET_VALUES
        or REDACTION_MARKER.casefold() in normalized
        or bool(_ENV_PLACEHOLDER_RE.fullmatch(stripped))
    )


def _redact_sensitive_leaf(value, *, depth: int = 0):
    if value is None or isinstance(value, bool):
        return value
    if depth >= _MAX_STRUCTURED_DEPTH:
        return REDACTION_MARKER
    if isinstance(value, dict):
        return {
            str(k): _redact_sensitive_leaf(_decode_tool_arg(v), depth=depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [
            _redact_sensitive_leaf(_decode_tool_arg(item), depth=depth + 1)
            for item in value
        ]
    if _is_safe_secret_placeholder(str(value)):
        return value
    return REDACTION_MARKER


def _redact_json_pairs_in_text(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        raw = match.group("value")
        if raw.startswith('"'):
            try:
                decoded = json.loads(raw, parse_constant=_reject_json_constant)
            except (ValueError, RecursionError):
                decoded = raw[1:-1]
            if isinstance(decoded, str) and _is_safe_secret_placeholder(decoded):
                return match.group(0)
            return match.group("prefix") + json.dumps(REDACTION_MARKER)
        return match.group("prefix") + json.dumps(REDACTION_MARKER)

    for _ in range(4):
        updated = _JSON_SENSITIVE_PAIR_RE.sub(replace, text)
        if updated == text:
            break
        text = updated
    return text


def _redact_structured(value, *, depth: int = 0):
    if depth >= _MAX_STRUCTURED_DEPTH:
        if isinstance(value, str):
            return redact_sensitive_text(_redact_json_pairs_in_text(value))
        return REDACTION_MARKER
    decoded = _decode_tool_arg(value)
    if isinstance(decoded, dict):
        redacted = {}
        for key, item in decoded.items():
            key_text = str(key)
            if _SENSITIVE_KEY_RE.match(key_text.strip()):
                redacted[key_text] = _redact_sensitive_leaf(_decode_tool_arg(item), depth=depth + 1)
            else:
                redacted[key_text] = _redact_structured(item, depth=depth + 1)
        return redacted
    if isinstance(decoded, list):
        return [_redact_structured(item, depth=depth + 1) for item in decoded]
    if isinstance(decoded, str):
        return redact_sensitive_text(_redact_json_pairs_in_text(decoded))
    return decoded


def _redact_tool_result_text(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped, parse_constant=_reject_json_constant)
        except (ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, (dict, list)):
            return json.dumps(_redact_structured(parsed), ensure_ascii=False, allow_nan=False, sort_keys=True)
    return _redact_json_pairs_in_text(text)


def _format_tool_call(call: dict) -> str:
    name = str(call.get("name") or "tool").strip() or "tool"
    args = call.get("args")
    if args is not None:
        redacted = _redact_structured(args)
        serialized = json.dumps(redacted, ensure_ascii=False, allow_nan=False, sort_keys=True)
        return f"{name} {serialized}"
    return name


def _project_from_workspace_uris(raw: str) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    try:
        uris = json.loads(raw)
    except ValueError:
        return ""
    if not isinstance(uris, list):
        return ""
    for item in uris:
        if not isinstance(item, str) or not item.strip():
            continue
        parsed = urlparse(item.strip())
        if parsed.scheme == "file" and parsed.path:
            return unquote(parsed.path)
        return item.strip()
    return ""


def resolve_agy_location(
    path: Path,
    source_path: Path | None = None,
    conversation_id: str | None = None,
) -> tuple[str, Path | None]:
    origin = source_path or path
    parents = origin.parents
    agy_home: Path | None = None
    inferred_id = ""
    if len(parents) >= 3 and origin.parent.name == "logs" and parents[1].name == ".system_generated":
        inferred_id = parents[2].name
        if len(parents) >= 5 and parents[3].name == "brain":
            agy_home = parents[4]
    elif origin.stem not in {"transcript", "transcript_full"}:
        inferred_id = origin.stem
    conv_id = (conversation_id or inferred_id).strip()
    if not conv_id or len(conv_id) > 256:
        raise ValueError("missing Antigravity conversation identity")
    return conv_id, agy_home


def read_agy_summary_metadata_batch(
    agy_home: Path | None,
    conversation_ids: Iterable[str],
) -> tuple[dict[str, dict] | None, str]:
    """Read sanitized summary metadata in one short read-only transaction.

    Returns ``(metadata_by_id, status)`` where ``status`` is one of ``"ok"``,
    ``"absent"``, ``"locked"``, or ``"unreadable"``. Titles and project paths
    are redacted before return, and missing rows map to canonical empty metadata.
    """
    ids = list(dict.fromkeys(cid for cid in conversation_ids if isinstance(cid, str) and cid))
    if not ids:
        return {}, "ok"
    if agy_home is None:
        return {cid: _empty_metadata() for cid in ids}, "absent"
    db_path = agy_home / "conversation_summaries.db"
    if db_path.is_symlink() or not db_path.is_file():
        return {cid: _empty_metadata() for cid in ids}, "absent"
    try:
        conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.25)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA trusted_schema = OFF")
            deadline = time.monotonic() + 2.0
            conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
            conn.execute("BEGIN")
            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(conversation_summaries)")
            }
            wanted = [
                col
                for col in (
                    "title",
                    "workspace_uris",
                    "parent_conversation_id",
                    "spawner_conversation_id",
                    "nesting_depth",
                )
                if col in cols
            ]
            if not wanted or "conversation_id" not in cols:
                return {cid: _empty_metadata() for cid in ids}, "ok"
            has_parents = bool(
                conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conversation_parents'"
                ).fetchone()
            )
            results = {cid: _empty_metadata() for cid in ids}
            for start in range(0, len(ids), _SUMMARY_PAGE_SIZE):
                chunk = ids[start:start + _SUMMARY_PAGE_SIZE]
                placeholders = ",".join("?" for _ in chunk)
                rows_by_id: dict[str, dict] = {}
                for row in conn.execute(
                    f"SELECT conversation_id, {', '.join(wanted)} FROM conversation_summaries "
                    f"WHERE conversation_id IN ({placeholders})",
                    chunk,
                ):
                    rows_by_id[str(row["conversation_id"])] = {col: row[col] for col in wanted}
                parents_by_id: dict[str, str] = {}
                if has_parents:
                    for prow in conn.execute(
                        f"SELECT conversation_id, parent_id FROM conversation_parents "
                        f"WHERE conversation_id IN ({placeholders})",
                        chunk,
                    ):
                        if prow["parent_id"]:
                            parents_by_id[str(prow["conversation_id"])] = str(prow["parent_id"]).strip()
                for cid in chunk:
                    meta = rows_by_id.get(cid)
                    fallback_parent = parents_by_id.get(cid, "")
                    if meta is None and not fallback_parent:
                        continue
                    meta = meta or {}
                    parent = (
                        str(meta.get("parent_conversation_id") or "").strip()
                        or str(meta.get("spawner_conversation_id") or "").strip()
                        or fallback_parent
                    )
                    depth = meta.get("nesting_depth") or 0
                    try:
                        depth_int = int(depth)
                    except (TypeError, ValueError):
                        depth_int = 0
                    results[cid] = {
                        "title": redact_sensitive_text(str(meta.get("title") or "").strip()),
                        "project": redact_sensitive_text(
                            _project_from_workspace_uris(str(meta.get("workspace_uris") or ""))
                        ),
                        "parent_conversation_id": parent or None,
                        "is_subagent": bool(parent) or depth_int > 0,
                    }
            return results, "ok"
        finally:
            conn.close()
    except sqlite3.Error as exc:
        code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
        if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_INTERRUPT):
            return None, "locked"
        return None, "unreadable"
    except (OSError, ValueError, TypeError):
        return None, "unreadable"


def read_agy_summary_metadata(agy_home: Path | None, conversation_id: str) -> tuple[dict | None, str]:
    """Read sanitized summary metadata for one conversation."""
    batch, status = read_agy_summary_metadata_batch(agy_home, (conversation_id,))
    if batch is None:
        return None, status
    return batch.get(conversation_id, _empty_metadata()), status


def parse_agy(
    path: Path,
    *,
    source_path: Path | None = None,
    conversation_id: str | None = None,
    metadata: dict | None = None,
) -> SessionRevision:
    conv_id, agy_home = resolve_agy_location(path, source_path, conversation_id)
    if metadata is not None:
        meta = metadata
    else:
        loaded, _ = read_agy_summary_metadata(agy_home, conv_id)
        meta = loaded if loaded is not None else _empty_metadata()

    events: list[Event] = []
    seen_keys: set[str] = set()

    def unique_step_key(record: dict, line_no: int) -> str:
        raw_index = record.get("step_index")
        if raw_index is not None:
            if type(raw_index) is not int or raw_index < 0:
                raise ValueError("invalid Antigravity step index")
            key = str(raw_index)
        else:
            key = f"line-{line_no}"
        if key in seen_keys:
            key = f"{key}@{line_no}"
        seen_keys.add(key)
        return key

    def optional_str(record: dict, field: str) -> str:
        value = record.get(field)
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError(f"invalid Antigravity {field}")
        return value

    def emit(event_id: str, role: str, text: str, timestamp: str, origin: str, kind: str, *, bounded: bool = False):
        pre_redacted = _redact_json_pairs_in_text(text)
        cleaned = (
            redact_sensitive_preview(pre_redacted, _TOOL_TEXT_LIMIT)
            if bounded
            else redact_sensitive_text(pre_redacted)
        )
        if cleaned.strip():
            events.append(Event(event_id, role, cleaned, timestamp, origin, kind))

    with path.open(encoding="utf-8") as stream:
        for line_no, raw_line in enumerate(stream, 1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except (ValueError, UnicodeError) as exc:
                raise ValueError("invalid Antigravity transcript record") from exc
            if not isinstance(record, dict):
                raise ValueError("invalid Antigravity transcript record")

            step_key = unique_step_key(record, line_no)
            timestamp = optional_str(record, "created_at")

            step_type = record.get("type")
            if step_type == "USER_INPUT":
                raw_content = optional_str(record, "content")
                if raw_content.strip():
                    extracted = _extract_user_text(raw_content)
                    if extracted:
                        user_text, user_origin, contexts = classify_user_content(extracted)
                        emit(f"{step_key}:user", "user", user_text, timestamp, user_origin, "message")
                        for idx, ctx in enumerate(contexts):
                            emit(
                                f"{step_key}:user_context:{idx}",
                                "context",
                                str(ctx.get("text") or ""),
                                timestamp,
                                str(ctx.get("user_origin") or "summary"),
                                "user_context",
                            )
            elif step_type == "PLANNER_RESPONSE":
                # Deliberately exclude record.get("thinking") from indexed evidence.
                content = optional_str(record, "content")
                if content.strip():
                    emit(f"{step_key}:assistant", "assistant", content, timestamp, "assistant", "message")
                tool_calls = record.get("tool_calls")
                if tool_calls is not None and not isinstance(tool_calls, list):
                    raise ValueError("invalid Antigravity tool calls")
                if isinstance(tool_calls, list):
                    for idx, call in enumerate(tool_calls):
                        if isinstance(call, dict):
                            emit(
                                f"{step_key}:tool:{idx}",
                                "tool",
                                _format_tool_call(call),
                                timestamp,
                                "tool",
                                "tool_use",
                                bounded=True,
                            )
            elif step_type == "GENERIC":
                parts: list[str] = []
                content = optional_str(record, "content")
                if content.strip():
                    parts.append(_redact_tool_result_text(content))
                error = optional_str(record, "error")
                if error.strip() and error.strip() not in content:
                    parts.append(f"Error: {_redact_tool_result_text(error.strip())}")
                if parts:
                    emit(
                        f"{step_key}:tool_result",
                        "tool",
                        "\n".join(parts),
                        timestamp,
                        "tool",
                        "tool_result",
                        bounded=True,
                    )
            elif step_type == "SYSTEM_MESSAGE":
                content = optional_str(record, "content")
                if content.strip():
                    emit(
                        f"{step_key}:system",
                        "context",
                        content,
                        timestamp,
                        "system",
                        "system_message",
                        bounded=True,
                    )

    parent_id = meta.get("parent_conversation_id")
    parent_session_id = (
        (parent_id if parent_id.startswith("agy:") else f"agy:{parent_id}")
        if isinstance(parent_id, str) and parent_id.strip()
        else None
    )
    return SessionRevision(
        session_id=f"agy:{conv_id}",
        events=tuple(events),
        source="agy",
        project=redact_sensitive_text(str(meta.get("project") or "")),
        title=redact_sensitive_text(str(meta.get("title") or "")),
        parent_session_id=parent_session_id,
        is_subagent=bool(meta.get("is_subagent", False)) or parent_session_id is not None,
        parser_version="agy-v1",
    )
