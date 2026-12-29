"""Antigravity (agy) transcript parser, excluding model thinking blocks."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

from session_search.capture.parsers.base import (
    classify_user_content,
    redact_sensitive_preview,
    redact_sensitive_text,
    strip_injected_context_text,
)
from session_search.core.records import Event, SessionRevision

_USER_REQUEST_RE = re.compile(
    r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>",
    flags=re.DOTALL,
)
_TRAILING_META_RE = re.compile(
    r"<(?P<tag>ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)\b[^>]*>.*?</(?P=tag)>",
    flags=re.DOTALL,
)
_TOOL_TEXT_LIMIT = 12000


def _extract_user_text(content: str) -> str:
    requests = [match.strip() for match in _USER_REQUEST_RE.findall(content) if match.strip()]
    if requests:
        return "\n\n".join(requests)
    cleaned = _TRAILING_META_RE.sub("", content).strip()
    return strip_injected_context_text(cleaned).strip()


def _decode_tool_arg(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _format_tool_call(call: dict) -> str:
    name = str(call.get("name") or "tool").strip() or "tool"
    args = call.get("args")
    if isinstance(args, dict):
        decoded = {str(k): _decode_tool_arg(v) for k, v in args.items()}
        serialized = json.dumps(decoded, ensure_ascii=False, sort_keys=True)
        return f"{name} {serialized}"
    if args is not None:
        return f"{name} {json.dumps(args, ensure_ascii=False)}"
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


def _resolve_source_location(
    path: Path,
    source_path: Path | None,
    conversation_id: str | None,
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


def _read_summary_metadata(agy_home: Path | None, conversation_id: str) -> dict:
    if agy_home is None:
        return {}
    db_path = agy_home / "conversation_summaries.db"
    if not db_path.is_file():
        return {}
    try:
        conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.25)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA trusted_schema = OFF")
            deadline = time.monotonic() + 1.0
            conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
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
                return {}
            row = conn.execute(
                f"SELECT {', '.join(wanted)} FROM conversation_summaries WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            meta: dict = {}
            if row is not None:
                for col in wanted:
                    meta[col] = row[col]
            parent = (
                str(meta.get("parent_conversation_id") or "").strip()
                or str(meta.get("spawner_conversation_id") or "").strip()
            )
            if not parent:
                has_parents = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conversation_parents'"
                ).fetchone()
                if has_parents:
                    prow = conn.execute(
                        "SELECT parent_id FROM conversation_parents WHERE conversation_id = ?",
                        (conversation_id,),
                    ).fetchone()
                    if prow and prow[0]:
                        parent = str(prow[0]).strip()
            depth = meta.get("nesting_depth") or 0
            try:
                depth_int = int(depth)
            except (TypeError, ValueError):
                depth_int = 0
            return {
                "title": str(meta.get("title") or "").strip(),
                "project": _project_from_workspace_uris(str(meta.get("workspace_uris") or "")),
                "parent_conversation_id": parent or None,
                "is_subagent": bool(parent) or depth_int > 0,
            }
        finally:
            conn.close()
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return {}


def parse_agy(
    path: Path,
    *,
    source_path: Path | None = None,
    conversation_id: str | None = None,
    metadata: dict | None = None,
) -> SessionRevision:
    conv_id, agy_home = _resolve_source_location(path, source_path, conversation_id)
    meta = metadata if metadata is not None else _read_summary_metadata(agy_home, conv_id)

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

    def emit(event_id: str, role: str, text: str, timestamp: str, origin: str, kind: str, *, bounded: bool = False):
        cleaned = (
            redact_sensitive_preview(text, _TOOL_TEXT_LIMIT)
            if bounded
            else redact_sensitive_text(text)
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
            timestamp = record.get("created_at") or ""
            if not isinstance(timestamp, str):
                raise ValueError("invalid Antigravity timestamp")

            step_type = record.get("type")
            if step_type == "USER_INPUT":
                raw_content = record.get("content")
                if isinstance(raw_content, str) and raw_content.strip():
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
                content = record.get("content")
                if isinstance(content, str) and content.strip():
                    emit(f"{step_key}:assistant", "assistant", content, timestamp, "assistant", "message")
                tool_calls = record.get("tool_calls")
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
                content = record.get("content")
                if isinstance(content, str) and content.strip():
                    parts.append(content)
                error = record.get("error")
                if isinstance(error, str) and error.strip() and error.strip() not in (content or ""):
                    parts.append(f"Error: {error.strip()}")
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
                content = record.get("content")
                if isinstance(content, str) and content.strip():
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
