import asyncio
import json
import os
import sqlite3
import time

import pytest

from session_search.capture.local import capture_file, capture_home, capture_providers
from session_search.capture.parsers.agy import parse_agy
from session_search.capture.sync import sync_once
from session_search.core.embeddings import EmbeddingIdentity
from session_search.core.providers import load_providers
from session_search.core.records import Event, SearchQuery, SessionRevision
from session_search.interfaces.capture_status import capture_status
from session_search.interfaces.cli import main
from session_search.interfaces.mcp import create_mcp
from session_search.storage.catalog import Catalog
from session_search.storage.semantic import hybrid_search, index_pending
from session_search.storage.snapshots import activate_replica, create_snapshot


def agy_transcript(home, conv_id, records, *, filename="transcript_full.jsonl"):
    path = home / "brain" / conv_id / ".system_generated" / "logs" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def create_summaries_db(home, rows=(), parents=()):
    home.mkdir(parents=True, exist_ok=True)
    db_path = home / "conversation_summaries.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """CREATE TABLE conversation_summaries (
                conversation_id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                workspace_uris TEXT NOT NULL DEFAULT '',
                parent_conversation_id TEXT NOT NULL DEFAULT '',
                spawner_conversation_id TEXT NOT NULL DEFAULT '',
                non_top_level NUMERIC NOT NULL DEFAULT 0,
                nesting_depth INTEGER NOT NULL DEFAULT 0
            )"""
        )
        conn.execute(
            "CREATE TABLE conversation_parents (conversation_id TEXT PRIMARY KEY, parent_id TEXT NOT NULL)"
        )
        conn.executemany(
            "INSERT INTO conversation_summaries VALUES (?,?,?,?,?,?,?)",
            rows,
        )
        conn.executemany(
            "INSERT INTO conversation_parents VALUES (?,?)",
            parents,
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def user_step(step, text, ts="2026-01-01T12:00:00Z", *, wrapped=True):
    content = (
        f"<USER_REQUEST>\n{text}\n</USER_REQUEST>\n"
        "<ADDITIONAL_METADATA>\nThe current local time is: 2026-01-01T07:00:00-05:00.\n</ADDITIONAL_METADATA>\n"
        "<USER_SETTINGS_CHANGE>\nModel set.\n</USER_SETTINGS_CHANGE>"
        if wrapped
        else text
    )
    return {
        "step_index": step,
        "source": "USER_EXPLICIT",
        "type": "USER_INPUT",
        "status": "DONE",
        "created_at": ts,
        "content": content,
    }


def planner_step(step, *, content=None, thinking=None, tool_calls=None, ts="2026-01-01T12:00:01Z"):
    record = {
        "step_index": step,
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "created_at": ts,
    }
    if content is not None:
        record["content"] = content
    if thinking is not None:
        record["thinking"] = thinking
    if tool_calls is not None:
        record["tool_calls"] = tool_calls
    return record


def generic_step(step, content, *, error=None, exit_code=None, ts="2026-01-01T12:00:02Z"):
    record = {
        "step_index": step,
        "source": "MODEL",
        "type": "GENERIC",
        "status": "DONE",
        "created_at": ts,
        "content": content,
    }
    if error is not None:
        record["error"] = error
    if exit_code is not None:
        record["exit_code"] = exit_code
    return record


def test_agy_parser_extracts_messages_tools_system_and_excludes_thinking(tmp_path):
    secret = "x" * 30
    home = tmp_path / "agy"
    path = agy_transcript(home, "conv-001", [
        user_step(0, f"check backup restore Authorization: Bearer {secret}"),
        planner_step(
            1,
            thinking="private chain of thought must never be indexed",
            tool_calls=[{"name": "run_command", "args": {"CommandLine": json.dumps("uptime"), "WaitMs": "5000"}}],
        ),
        generic_step(2, "Created At: now\nload average: 0.42\n" + ("a" * 13000), error="minor warning", exit_code=0),
        {"step_index": 3, "source": "SYSTEM", "type": "SYSTEM_MESSAGE", "status": "DONE",
         "created_at": "2026-01-01T12:00:03Z", "content": "background task finished"},
        {"step_index": 4, "source": "MODEL", "type": "FUTURE_UNKNOWN_STEP", "status": "DONE",
         "created_at": "2026-01-01T12:00:04Z", "content": "ignored future step"},
        planner_step(4, content="visible final answer with token=" + secret, thinking="more hidden reasoning"),
    ])

    session = parse_agy(path)
    assert session.session_id == "agy:conv-001"
    assert session.source == "agy"
    assert session.parser_version == "agy-v1"
    assert len({e.event_id for e in session.events}) == len(session.events)

    by_role = {}
    for event in session.events:
        by_role.setdefault(event.role, []).append(event)

    assert len(by_role["user"]) == 1
    assert "check backup restore" in by_role["user"][0].text
    assert "ADDITIONAL_METADATA" not in by_role["user"][0].text
    assert "USER_SETTINGS_CHANGE" not in by_role["user"][0].text
    assert secret not in by_role["user"][0].text

    assert len(by_role["assistant"]) == 1
    assert "visible final answer" in by_role["assistant"][0].text
    assert secret not in by_role["assistant"][0].text

    all_text = "\n".join(e.text for e in session.events)
    assert "private chain of thought" not in all_text
    assert "more hidden reasoning" not in all_text
    assert "ignored future step" not in all_text
    assert "run_command" in all_text and '"CommandLine": "uptime"' in all_text
    assert "load average: 0.42" in all_text
    assert "background task finished" in all_text
    assert any(e.role == "context" and e.kind == "system_message" for e in session.events)
    assert all(len(e.text) <= 12000 for e in by_role["tool"])


def test_agy_summary_db_enrichment_and_subagent_rules(tmp_path):
    home = tmp_path / "agy"
    create_summaries_db(
        home,
        rows=[
            ("top-1", "Deploy audit", '["file:///work/my%20project"]', "", "", 0, 0),
            ("headless-1", "Headless review", '["file:///work/headless"]', "", "", 1, 0),
            ("child-1", "Subagent task", '["file:///work/my%20project"]', "", "top-1", 1, 1),
            ("child-2", "Legacy parent link", '["file:///work/my%20project"]', "", "", 0, 0),
        ],
        parents=[("child-2", "top-1")],
    )
    p_top = agy_transcript(home, "top-1", [user_step(0, "audit deployment")])
    p_headless = agy_transcript(home, "headless-1", [user_step(0, "run print mode audit")])
    p_child1 = agy_transcript(home, "child-1", [user_step(0, "check logs")])
    p_child2 = agy_transcript(home, "child-2", [user_step(0, "check metrics")])

    top = parse_agy(p_top)
    assert top.title == "Deploy audit"
    assert top.project == "/work/my project"
    assert top.parent_session_id is None
    assert top.is_subagent is False

    headless = parse_agy(p_headless)
    assert headless.is_subagent is False
    assert headless.parent_session_id is None

    child1 = parse_agy(p_child1)
    assert child1.parent_session_id == "agy:top-1"
    assert child1.is_subagent is True

    child2 = parse_agy(p_child2)
    assert child2.parent_session_id == "agy:top-1"
    assert child2.is_subagent is True

    # Corrupt summary DB must not block transcript capture.
    (home / "conversation_summaries.db").write_text("not a sqlite database", encoding="utf-8")
    fallback = parse_agy(p_top)
    assert fallback.session_id == "agy:top-1"
    assert fallback.title == "" and fallback.project == "" and fallback.is_subagent is False


def test_agy_discovery_prefers_full_transcript_and_preserves_citations(tmp_path):
    home = tmp_path / "agy"
    full_path = agy_transcript(home, "conv-both", [user_step(0, "untruncated full evidence")],
                               filename="transcript_full.jsonl")
    agy_transcript(home, "conv-both", [user_step(0, "truncated compact summary")],
                   filename="transcript.jsonl")
    agy_transcript(home, "conv-compact-only", [user_step(0, "fallback compact evidence")],
                   filename="transcript.jsonl")

    with full_path.open("a", encoding="utf-8") as stream:
        stream.write('{"partial":')

    with Catalog(tmp_path / "catalog") as catalog:
        first = capture_home(catalog, home, "device", source="agy")
        assert first["discovered"] == 2
        assert first["counts"] == {"captured": 2}
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"unchanged": 2}

        full_hits = catalog.search(SearchQuery("untruncated", sources=["agy"]))["results"]
        assert {h["citation"]["session_id"] for h in full_hits} == {"agy:conv-both"}
        assert not catalog.search(SearchQuery("truncated", sources=["agy"]))["results"]
        compact_hits = catalog.search(SearchQuery("fallback", sources=["agy"]))["results"]
        assert {h["citation"]["session_id"] for h in compact_hits} == {"agy:conv-compact-only"}

        citation = full_hits[0]["citation"]
        agy_transcript(home, "conv-both", [user_step(0, "updated replacement text")],
                       filename="transcript_full.jsonl")
        assert capture_file(catalog, full_path, "device", source="agy")["status"] == "captured"
        full_path.unlink()
        assert catalog.context([citation])["results"][0]["status"] == "ok"


class SyntheticProvider:
    identity = EmbeddingIdentity("synthetic", dimensions=2)

    def embed(self, text, *, query=False):
        return [1, 0]


def test_agy_provider_policy_defaults_replication_and_cli_capture(tmp_path, capsys):
    assert load_providers(None)["agy"]["capture_enabled"] is False
    config = tmp_path / "providers.toml"
    config.write_text("[providers.agy]\ncapture_enabled = true\nsearch_by_default = false\n")
    assert load_providers(config)["agy"]["capture_enabled"] is True

    agy = tmp_path / "agy"
    agy_transcript(agy, "conv-policy", [user_step(0, "retained recovery note")])
    root = tmp_path / "catalog"

    # CLI capture respects byte budget and --agy-home.
    base_cmd = ["--data-dir", str(root), "--providers-config", str(config), "capture",
                "--codex-home", str(tmp_path / "absent"), "--agy-home", str(agy),
                "--producer", "device", "--reserve-bytes", "0", "--max-bytes"]
    assert main([*base_cmd, "1"]) == 0
    assert json.loads(capsys.readouterr().out)["providers"]["agy"]["counts"] == {"deferred": 1}

    assert main([*base_cmd, "100000"]) == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["providers"]["codex"]["status"] == "disabled"
    assert captured["providers"]["agy"]["counts"] == {"captured": 1}

    def ids(catalog, **filters):
        return {r["citation"]["session_id"] for r in catalog.search(SearchQuery("recovery", **filters))["results"]}

    with Catalog(root) as catalog:
        catalog.ingest(SessionRevision("codex-1", (Event("e", "user", "recovery note"),), source="codex"),
                       producer="device", request_id="codex-1")
        index_pending(catalog, SyntheticProvider())
        assert catalog.source_defaults()["agy"] is True
        assert ids(catalog) == {"codex-1", "agy:conv-policy"}
        assert {"source": "agy", "sessions": 1, "events": 1} in catalog.status()["sources"]

    # Apply search_by_default = false on primary and verify replication preserves it.
    assert main(["--data-dir", str(root), "--providers-config", str(config), "configure-providers"]) == 0
    assert json.loads(capsys.readouterr().out)["source_defaults"]["agy"] is False

    with Catalog(root) as catalog:
        assert ids(catalog) == {"codex-1"}
        assert ids(catalog, literal=True) == {"codex-1"}
        assert {r["citation"]["session_id"] for r in hybrid_search(
            catalog, SearchQuery("synonym"), SyntheticProvider())["results"]} == {"codex-1"}
        assert ids(catalog, sources=["agy"]) == {"agy:conv-policy"}
        assert ids(catalog, all_sources=True) == {"codex-1", "agy:conv-policy"}
        create_snapshot(catalog, tmp_path / "snapshot", search_only=True)

    activate_replica(tmp_path / "snapshot", tmp_path / "replica")
    with Catalog(tmp_path / "replica", readonly=True) as replica:
        assert ids(replica) == {"codex-1"}
        assert ids(replica, sources=["agy"]) == {"agy:conv-policy"}

    # Disabling capture preserves previously indexed agy history.
    config.write_text("[providers.agy]\ncapture_enabled = false\n")
    with Catalog(root) as catalog:
        result = capture_providers(catalog, tmp_path / "absent", "device", agy_home=agy, providers_config=config)
        assert result["providers"]["agy"]["status"] == "disabled"
        assert ids(catalog, sources=["agy"]) == {"agy:conv-policy"}


def test_agy_remote_sync_raw_upload_http_filters_and_status(tmp_path):
    from test_raw_reconciliation import setup

    server, client, _, _ = setup(tmp_path)
    with Catalog(server) as catalog:
        catalog.configure_sources({"agy": False})

    config = tmp_path / "providers.toml"
    config.write_text("[providers.agy]\ncapture_enabled = true\nsearch_by_default = false\n")
    agy = tmp_path / "agy"
    agy_transcript(agy, "conv-remote", [user_step(0, "remote agy recovery")])

    root = tmp_path / "client"
    result = sync_once(
        root, tmp_path / "absent", "d", client=client, agy_home=agy,
        providers_config=config, max_bytes=100000, max_pending_bytes=100000,
        reserve_bytes=0, archive_raw=True, chunk_raw=True,
    )
    assert result["status"] == "complete"
    assert result["flush_after"]["sent"] == 1
    assert capture_status(root)["providers"]["agy"]["counts"] == {"captured": 1}
    assert not client.read("search", {"text": "recovery"})["results"]
    hits = client.read("search", {"text": "recovery", "sources": ["agy"]})
    assert {r["citation"]["session_id"] for r in hits["results"]} == {"agy:conv-remote"}
    assert client.read("context", {"citations": [hits["results"][0]["citation"]]})["results"]
    with Catalog(server, readonly=True) as catalog:
        assert catalog.db.execute("SELECT COUNT(*) FROM raw_sources").fetchone()[0] == 1


def test_agy_current_thread_exclusion_cli_and_mcp(tmp_path, monkeypatch, capsys):
    agy = tmp_path / "agy"
    create_summaries_db(
        agy,
        rows=[
            ("conv-current", "Current", '["file:///work/app"]', "", "", 0, 0),
            ("conv-child", "Child", '["file:///work/app"]', "", "conv-current", 1, 1),
            ("conv-past", "Past", '["file:///work/app"]', "", "", 0, 0),
        ],
    )
    for cid in ("conv-current", "conv-child", "conv-past"):
        agy_transcript(agy, cid, [user_step(0, "shared recovery topic")])

    root = tmp_path / "catalog"
    with Catalog(root) as catalog:
        assert capture_home(catalog, agy, "device", source="agy")["counts"] == {"captured": 3}

    # CLI search honors ANTIGRAVITY_CONVERSATION_ID and excludes parent + subagent tree.
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    monkeypatch.setenv("ANTIGRAVITY_CONVERSATION_ID", "conv-current")
    assert main(["--data-dir", str(root), "search", "recovery", "--include-subagents"]) == 0
    cli_hits = json.loads(capsys.readouterr().out)["results"]
    assert {h["citation"]["session_id"] for h in cli_hits} == {"agy:conv-past"}

    assert main(["--data-dir", str(root), "search", "recovery",
                 "--include-subagents", "--include-current-session"]) == 0
    cli_all = json.loads(capsys.readouterr().out)["results"]
    assert {h["citation"]["session_id"] for h in cli_all} == {
        "agy:conv-current", "agy:conv-child", "agy:conv-past",
    }

    async def run():
        server = create_mcp(root)

        async def search(**options):
            response = await server.call_tool("search", {"text": "recovery", "include_subagents": True, **options})
            data = json.loads(response.content[0].text)
            return {r["citation"]["session_id"] for r in data["results"]}, data["current_thread_exclusion"]

        # Inherited ANTIGRAVITY_CONVERSATION_ID works.
        assert await search() == ({"agy:conv-past"}, "applied")

        # Without env var, explicit bare ID and agy:-prefixed ID both exclude the tree.
        monkeypatch.delenv("ANTIGRAVITY_CONVERSATION_ID")
        assert await search() == ({"agy:conv-current", "agy:conv-child", "agy:conv-past"}, "unknown")
        assert await search(current_session_id="conv-current") == ({"agy:conv-past"}, "applied")
        assert await search(current_session_id="agy:conv-current") == ({"agy:conv-past"}, "applied")
        assert await search(
            current_session_id="conv-current", include_current_session=True
        ) == ({"agy:conv-current", "agy:conv-child", "agy:conv-past"}, "disabled_by_request")

    asyncio.run(run())


def test_agy_parser_rejects_malformed_input(tmp_path):
    bad_json = tmp_path / "conv-bad.jsonl"
    bad_json.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_agy(bad_json)

    non_dict = tmp_path / "conv-list.jsonl"
    non_dict.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_agy(non_dict)

    no_id = tmp_path / "transcript_full.jsonl"
    no_id.write_text(json.dumps(user_step(0, "hello")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_agy(no_id)

    bad_step = tmp_path / "conv-step.jsonl"
    bad_step.write_text(json.dumps({"step_index": True, "type": "USER_INPUT", "content": "hi"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_agy(bad_step)

    bad_ts = tmp_path / "conv-ts.jsonl"
    bad_ts.write_text(json.dumps({"step_index": 0, "type": "USER_INPUT", "created_at": 123, "content": "hi"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_agy(bad_ts)


def test_agy_redacts_structured_tool_arguments_before_serialization(tmp_path):
    home = tmp_path / "agy"
    path = agy_transcript(home, "conv-secrets", [
        planner_step(
            0,
            tool_calls=[{
                "name": "http_request",
                "args": {
                    "password": json.dumps("super-secret-pass"),
                    "api_key": "live-key-999999",
                    "Authorization": "Bearer nested-bearer-secret-12345",
                    "payload": json.dumps({
                        "client_secret": "nested-client-secret",
                        "db_password": "nested-db-password",
                        "safe_token": "$ENV_TOKEN",
                        "example_secret": "example",
                        "max_tokens": 4096,
                    }),
                },
            }],
        ),
    ])
    session = parse_agy(path)
    text = "\n".join(e.text for e in session.events)
    for leaked in (
        "super-secret-pass",
        "live-key-999999",
        "nested-bearer-secret-12345",
        "nested-client-secret",
        "nested-db-password",
    ):
        assert leaked not in text
    assert "[REDACTED]" in text
    assert "$ENV_TOKEN" in text
    assert '"max_tokens": 4096' in text


def test_agy_recaptures_when_summary_metadata_becomes_available_and_on_force(tmp_path):
    home = tmp_path / "agy"
    agy_transcript(home, "parent-1", [user_step(0, "parent topic alpha")])
    agy_transcript(home, "child-1", [user_step(0, "child topic alpha")])

    with Catalog(tmp_path / "catalog") as catalog:
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"captured": 2}
        # Before summary DB exists, child is not yet linked to parent.
        hits_before = catalog.search(SearchQuery("alpha", exclude_sessions=("agy:parent-1",), include_subagents=True))
        assert {h["citation"]["session_id"] for h in hits_before["results"]} == {"agy:child-1"}

        # Summary DB becomes available later without touching transcript files.
        create_summaries_db(
            home,
            rows=[
                ("parent-1", "Parent title", '["file:///work/repo"]', "", "", 0, 0),
                ("child-1", "Child title", '["file:///work/repo"]', "", "parent-1", 1, 1),
            ],
        )
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"captured": 2}
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"unchanged": 2}
        # Forced recapture must not raise an idempotency-key conflict.
        assert capture_home(catalog, home, "device", source="agy", force=True)["counts"] == {"captured": 2}

        hits_after = catalog.search(SearchQuery("alpha", exclude_sessions=("agy:parent-1",), include_subagents=True))
        assert hits_after["results"] == []
        scoped = catalog.search(SearchQuery("alpha", project="/work/repo"))
        assert {h["citation"]["session_id"] for h in scoped["results"]} == {"agy:parent-1"}


def test_agy_restores_full_transcript_after_compact_fallback_local_and_remote(tmp_path):
    from test_raw_reconciliation import setup

    # Local Catalog transition: full -> compact -> full.
    home = tmp_path / "agy-local"
    full = agy_transcript(home, "conv-switch", [user_step(0, "untruncated full alpha")],
                          filename="transcript_full.jsonl")
    agy_transcript(home, "conv-switch", [user_step(0, "truncated compact beta")],
                   filename="transcript.jsonl")
    held = full.with_suffix(".hold")

    with Catalog(tmp_path / "catalog") as catalog:
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"captured": 1}
        assert catalog.search(SearchQuery("untruncated"))["results"]
        assert not catalog.search(SearchQuery("truncated"))["results"]

        full.rename(held)
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"captured": 1}
        assert not catalog.search(SearchQuery("untruncated"))["results"]
        assert catalog.search(SearchQuery("truncated"))["results"]

        held.rename(full)
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"captured": 1}
        assert catalog.search(SearchQuery("untruncated"))["results"]
        assert not catalog.search(SearchQuery("truncated"))["results"]
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"unchanged": 1}

    # Remote sync transition: full -> compact -> full through UploadQueue and server.
    server, client, _, _ = setup(tmp_path / "remote")
    config = tmp_path / "providers.toml"
    config.write_text("[providers.agy]\ncapture_enabled = true\n")
    remote_agy = tmp_path / "agy-remote"
    rfull = agy_transcript(remote_agy, "conv-rswitch", [user_step(0, "untruncated remote alpha")],
                           filename="transcript_full.jsonl")
    agy_transcript(remote_agy, "conv-rswitch", [user_step(0, "truncated remote beta")],
                   filename="transcript.jsonl")
    rheld = rfull.with_suffix(".hold")
    client_root = tmp_path / "client"

    def run_sync():
        return sync_once(
            client_root, tmp_path / "absent", "d", client=client, agy_home=remote_agy,
            providers_config=config, max_bytes=100000, max_pending_bytes=100000,
            reserve_bytes=0, archive_raw=True, chunk_raw=True,
        )

    assert run_sync()["status"] == "complete"
    assert client.read("search", {"text": "untruncated"})["results"]

    rfull.rename(rheld)
    assert run_sync()["status"] == "complete"
    assert not client.read("search", {"text": "untruncated"})["results"]
    assert client.read("search", {"text": "truncated"})["results"]

    rheld.rename(rfull)
    assert run_sync()["status"] == "complete"
    assert client.read("search", {"text": "untruncated"})["results"]
    assert not client.read("search", {"text": "truncated"})["results"]


def test_agy_defers_empty_or_incomplete_transcript_without_wiping_head(tmp_path):
    home = tmp_path / "agy"
    agy_transcript(home, "conv-partial", [user_step(0, "compact evidence stays visible")],
                   filename="transcript.jsonl")
    full = home / "brain" / "conv-partial" / ".system_generated" / "logs" / "transcript_full.jsonl"

    with Catalog(tmp_path / "catalog") as catalog:
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"captured": 1}
        assert catalog.search(SearchQuery("compact"))["results"]

        # Unfinished first line (no trailing newline) must defer without clearing active head.
        full.write_text('{"step_index":0,"type":"USER_INPUT"', encoding="utf-8")
        res = capture_home(catalog, home, "device", source="agy")
        assert res["status"] == "partial"
        assert res["counts"] == {"deferred": 1}
        assert catalog.search(SearchQuery("compact"))["results"]

        # 0-byte file must also defer without clearing active head.
        full.write_text("", encoding="utf-8")
        res_empty = capture_home(catalog, home, "device", source="agy")
        assert res_empty["status"] == "partial"
        assert res_empty["counts"] == {"deferred": 1}
        assert catalog.search(SearchQuery("compact"))["results"]

        # Once a complete line lands, capture publishes it.
        agy_transcript(home, "conv-partial", [user_step(0, "complete full evidence")],
                       filename="transcript_full.jsonl")
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"captured": 1}
        assert catalog.search(SearchQuery("complete"))["results"]


def test_agy_malformed_generic_content_fails_per_file_only(tmp_path):
    home = tmp_path / "agy"
    agy_transcript(home, "conv-bad-generic", [
        {"step_index": 0, "source": "MODEL", "type": "GENERIC", "status": "DONE",
         "created_at": "2026-01-01T12:00:00Z", "content": 12345, "error": "boom"},
    ])
    agy_transcript(home, "conv-good", [user_step(0, "healthy sibling conversation")])

    with Catalog(tmp_path / "catalog") as catalog:
        result = capture_home(catalog, home, "device", source="agy")
        assert result["status"] == "partial"
        assert result["counts"] == {"captured": 1}
        assert len(result["errors"]) == 1
        assert result["errors"][0]["error"] == "ValueError"
        hits = catalog.search(SearchQuery("healthy"))["results"]
        assert {h["citation"]["session_id"] for h in hits} == {"agy:conv-good"}


def test_agy_raw_archives_are_excluded_from_codex_offload(tmp_path, monkeypatch):
    from session_search.core.records import canonical_json, digest
    from session_search.storage import offload as offload_mod
    from session_search.storage.snapshots import create_snapshot

    home = tmp_path / "agy"
    path = agy_transcript(home, "conv-old", [user_step(0, "old agy session")])
    old = time.time() - 40 * 86400
    os.utime(path, (old, old))

    with Catalog(tmp_path / "catalog") as catalog:
        assert capture_file(catalog, path, "device", archive_raw=True, source="agy")["status"] == "captured"
        snap = create_snapshot(catalog, tmp_path / "snapshot")
        receipt = {
            "version": 1,
            "status": "restore_verified",
            "receipts": [
                {"repository": "one", "snapshot": snap["snapshot"]},
                {"repository": "two", "snapshot": snap["snapshot"]},
            ],
        }
        receipt_path = tmp_path / "receipt.json"
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

        plan = offload_mod.plan_offload(catalog, receipt_path)
        assert plan["candidates"] == []

        # Even a crafted plan containing the agy raw_sources row must be skipped by apply_offload.
        raw_row = dict(catalog.db.execute("SELECT * FROM raw_sources").fetchone())
        crafted = {**plan, "candidates": [raw_row]}
        crafted.pop("plan_id", None)
        crafted["plan_id"] = digest(canonical_json(crafted).encode())

        monkeypatch.setattr(offload_mod, "writers_running", lambda: False)
        monkeypatch.setattr(offload_mod, "verify_offload_backups", lambda *a, **kw: {"status": "restore_verified"})
        applied = offload_mod.apply_offload(crafted, [], catalog=catalog, expected_plan_id=crafted["plan_id"])
        assert applied["removed"] == 0
        assert applied["skipped"] == 1
        assert path.exists()


def test_mcp_rejects_agy_exclusion_overflow_instead_of_silently_dropping(tmp_path):
    agy = tmp_path / "agy"
    agy_transcript(agy, "conv-target", [user_step(0, "shared recovery evidence")])
    agy_transcript(agy, "conv-other", [user_step(0, "shared recovery evidence")])

    root = tmp_path / "catalog"
    with Catalog(root) as catalog:
        assert capture_home(catalog, agy, "device", source="agy")["counts"] == {"captured": 2}

    async def run():
        server = create_mcp(root)
        # 99 distinct exclusions + bare current_session_id expands to 101 -> must reject, not weaken filter.
        distinct_99 = [f"other-{i}" for i in range(99)]
        with pytest.raises(Exception) as exc_info:
            await server.call_tool("search", {
                "text": "recovery",
                "exclude_sessions": distinct_99,
                "current_session_id": "conv-target",
            })
        assert "at most 100" in str(exc_info.value.__cause__ or exc_info.value)

        # Duplicates in exclude_sessions are deduplicated so the request still succeeds and excludes agy:conv-target.
        dups_99 = ["other-dup"] * 99
        response = await server.call_tool("search", {
            "text": "recovery",
            "exclude_sessions": dups_99,
            "current_session_id": "conv-target",
        })
        data = json.loads(response.content[0].text)
        assert data["current_thread_exclusion"] == "applied"
        assert {r["citation"]["session_id"] for r in data["results"]} == {"agy:conv-other"}

    asyncio.run(run())


def test_agy_redacts_json_tool_results_and_dollar_prefixed_secrets(tmp_path):
    home = tmp_path / "agy"
    path = agy_transcript(home, "conv-json-secrets", [
        planner_step(
            0,
            tool_calls=[{
                "name": "deploy",
                "args": {
                    "password": "$synthetic!secret123",
                    "api_key": "<secret>trailing",
                    "token": "[secret]suffix",
                    "safe_env": "${DEPLOY_TOKEN}",
                    "safe_tag": "<API_KEY>",
                },
            }],
        ),
        generic_step(
            1,
            json.dumps({
                "status": "ok",
                "credentials": {"api_key": "synthetic-result-abc", "nested": json.dumps({"password": "nested-res-pw"})},
            }),
        ),
        generic_step(
            2,
            'Created At: now\nCompleted At: now\n{"auth_token": "mixed-stdout-secret-999", "ok": true}',
        ),
    ])

    with Catalog(tmp_path / "catalog") as catalog:
        assert capture_file(catalog, path, "device", source="agy")["status"] == "captured"
        for leaked in (
            "$synthetic!secret123",
            "<secret>trailing",
            "[secret]suffix",
            "synthetic-result-abc",
            "nested-res-pw",
            "mixed-stdout-secret-999",
        ):
            assert catalog.search(SearchQuery(leaked, literal=True))["results"] == []
        assert catalog.search(SearchQuery("${DEPLOY_TOKEN}", literal=True))["results"]
        assert catalog.search(SearchQuery("<API_KEY>", literal=True))["results"]


def test_agy_preserves_subagent_metadata_during_summary_db_lock_and_hides_raw_meta_in_checkpoints(tmp_path):
    home = tmp_path / "agy"
    db_path = create_summaries_db(
        home,
        rows=[
            ("parent-lock", "Title with token=synthetic-metadata-abc", '["file:///work/secret-proj"]', "", "", 0, 0),
            ("child-lock", "Child title", '["file:///work/secret-proj"]', "", "parent-lock", 1, 1),
        ],
    )
    agy_transcript(home, "parent-lock", [user_step(0, "shared locked topic")])
    agy_transcript(home, "child-lock", [user_step(0, "shared locked topic")])

    with Catalog(tmp_path / "catalog") as catalog:
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"captured": 2}
        # Raw unredacted title/project must never appear in checkpoints table.
        cp_rows = [r[0] for r in catalog.db.execute("SELECT fingerprint FROM checkpoints")]
        assert all("synthetic-metadata-abc" not in row and "secret-proj" not in row for row in cp_rows)

        # Hold an exclusive write lock on conversation_summaries.db.
        locker = sqlite3.connect(db_path, timeout=0.25)
        try:
            locker.execute("BEGIN EXCLUSIVE")
            locked_res = capture_home(catalog, home, "device", source="agy")
            assert locked_res["status"] == "partial"
            assert locked_res["counts"] == {"deferred": 2}
            # Child must remain excluded under parent's filter during the lock outage.
            hits = catalog.search(
                SearchQuery("locked", exclude_sessions=("agy:parent-lock",), include_subagents=True)
            )
            assert hits["results"] == []
        finally:
            locker.rollback()
            locker.close()

        # Once unlocked, unchanged sessions stay unchanged.
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"unchanged": 2}


def test_agy_defers_no_evidence_transcripts_and_charges_byte_budget(tmp_path):
    home = tmp_path / "agy"
    agy_transcript(home, "conv-usable", [user_step(0, "compact evidence preserved")],
                   filename="transcript.jsonl")
    full = home / "brain" / "conv-usable" / ".system_generated" / "logs" / "transcript_full.jsonl"

    with Catalog(tmp_path / "catalog") as catalog:
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"captured": 1}

        # Blank newline, unknown step, or thinking-only record must defer without wiping head.
        for payload in (
            "\n",
            json.dumps({"step_index": 0, "type": "UNKNOWN_ONLY", "content": "ignored"}) + "\n",
            json.dumps(planner_step(0, thinking="private thought only")) + "\n",
        ):
            full.write_text(payload, encoding="utf-8")
            res = capture_home(catalog, home, "device", source="agy")
            assert res["status"] == "partial"
            assert res["counts"] == {"deferred": 1}
            assert catalog.search(SearchQuery("preserved"))["results"]

    # Post-read incomplete deferrals must charge admitted_source_bytes against max_bytes.
    budget_home = tmp_path / "agy-budget"
    for i in range(4):
        p = budget_home / "brain" / f"conv-inc-{i}" / ".system_generated" / "logs" / "transcript_full.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{"step_index":0,"type":"USER_INPUT","content":"' + ("x" * 10000), encoding="utf-8")
    agy_transcript(budget_home, "conv-z-valid", [user_step(0, "should wait for next budget")])

    with Catalog(tmp_path / "budget-catalog") as catalog:
        res = capture_home(catalog, budget_home, "device", source="agy", max_bytes=10100)
        assert res["status"] == "partial"
        assert res["counts"] == {"deferred": 5}
        assert 10000 <= res["admitted_source_bytes"] <= 10100
        assert not catalog.search(SearchQuery("budget"))["results"]


def test_agy_touch_timestamp_only_with_archive_raw_settles_to_unchanged(tmp_path):
    home = tmp_path / "agy"
    path = agy_transcript(home, "conv-touch", [user_step(0, "stable archived transcript")])

    with Catalog(tmp_path / "catalog") as catalog:
        assert capture_file(catalog, path, "device", archive_raw=True, source="agy")["status"] == "captured"
        assert capture_file(catalog, path, "device", archive_raw=True, source="agy")["status"] == "unchanged"

        # Timestamp-only touch changes mtime without altering bytes.
        st = path.stat()
        os.utime(path, (st.st_atime + 10, st.st_mtime + 10))
        assert capture_file(catalog, path, "device", archive_raw=True, source="agy")["status"] == "captured"

        pub_before = catalog.publication()
        receipts_before = catalog.db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0]
        assert capture_file(catalog, path, "device", archive_raw=True, source="agy")["status"] == "unchanged"
        assert catalog.publication() == pub_before
        assert catalog.db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0] == receipts_before


def test_agy_handles_nan_infinity_deep_nesting_and_json_secrets_in_all_roles(tmp_path):
    home = tmp_path / "agy"
    deep: dict = {"api_key": "deep-nested-secret-999"}
    for _ in range(50):
        deep = {"wrap": deep}
    path = agy_transcript(home, "conv-hardening", [
        user_step(0, 'check config {"api_key": "user-json-secret-111"}'),
        planner_step(
            1,
            content='example reply {"password": "assistant-json-secret-222"}',
            tool_calls=[{
                "name": "eval_num",
                "args": {
                    "x": "NaN",
                    "y": "Infinity",
                    "z": "-Infinity",
                    "deep": deep,
                },
            }],
        ),
        {"step_index": 2, "source": "SYSTEM", "type": "SYSTEM_MESSAGE", "status": "DONE",
         "created_at": "2026-01-01T12:00:02Z", "content": 'notice {"auth_token": "system-json-secret-333"}'},
    ])
    session = parse_agy(path)
    all_text = "\n".join(e.text for e in session.events)
    for leaked in (
        "deep-nested-secret-999",
        "user-json-secret-111",
        "assistant-json-secret-222",
        "system-json-secret-333",
    ):
        assert leaked not in all_text
    tool_event = next(e for e in session.events if e.kind == "tool_use")
    assert '"x": "NaN"' in tool_event.text
    assert '"y": "Infinity"' in tool_event.text
    assert '"z": "-Infinity"' in tool_event.text


def test_agy_outer_user_request_preserves_embedded_closing_tag(tmp_path):
    home = tmp_path / "agy"
    prompt = "How do I parse <USER_REQUEST>foo</USER_REQUEST> in Python?"
    raw = (
        f"<USER_REQUEST>\n{prompt}\n</USER_REQUEST>\n"
        "<ADDITIONAL_METADATA>\n<SKILL><ID>demo</ID></SKILL>\n</ADDITIONAL_METADATA>\n"
        "<USER_SETTINGS_CHANGE>\nModel set.\n</USER_SETTINGS_CHANGE>"
    )
    path = agy_transcript(home, "conv-outer-tag", [
        {"step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT", "status": "DONE",
         "created_at": "2026-01-01T12:00:00Z", "content": raw},
    ])
    session = parse_agy(path)
    assert len(session.events) == 1
    assert session.events[0].text == prompt


def test_agy_skips_symlinked_dirs_and_transcripts(tmp_path):
    home = tmp_path / "agy"
    outside = tmp_path / "outside"
    outside_file = outside / "secret.jsonl"
    outside.mkdir()
    outside_file.write_text(json.dumps(user_step(0, "outside secret text")) + "\n", encoding="utf-8")

    # Real conversation
    agy_transcript(home, "conv-real", [user_step(0, "inside real conversation")])

    # Symlinked conversation directory
    (home / "brain" / "conv-symdir").symlink_to(outside, target_is_directory=True)

    # Symlinked transcript_full.jsonl inside a real conversation dir
    sym_logs = home / "brain" / "conv-symfile" / ".system_generated" / "logs"
    sym_logs.mkdir(parents=True)
    (sym_logs / "transcript_full.jsonl").symlink_to(outside_file)

    with Catalog(tmp_path / "catalog") as catalog:
        res = capture_home(catalog, home, "device", source="agy")
        assert res["discovered"] == 1
        assert res["counts"] == {"captured": 1}
        assert not catalog.search(SearchQuery("outside"))["results"]
        assert catalog.search(SearchQuery("inside"))["results"]


def test_agy_absent_vs_empty_summary_db_does_not_recapture_and_batches_reads(tmp_path, monkeypatch):
    from session_search.capture.parsers import agy as agy_mod

    home = tmp_path / "agy"
    for i in range(5):
        agy_transcript(home, f"conv-batch-{i}", [user_step(0, f"batch topic {i}")])

    calls = []
    real_batch = agy_mod.read_agy_summary_metadata_batch

    def tracked_batch(agy_home, ids):
        calls.append(list(ids))
        return real_batch(agy_home, ids)

    monkeypatch.setattr(agy_mod, "read_agy_summary_metadata_batch", tracked_batch)

    with Catalog(tmp_path / "catalog") as catalog:
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"captured": 5}
        assert len(calls) == 1
        assert len(calls[0]) == 5

        # Creating an empty summaries DB (with no rows for these conversations) must not trigger recaptures.
        create_summaries_db(home, rows=[])
        calls.clear()
        assert capture_home(catalog, home, "device", source="agy")["counts"] == {"unchanged": 5}
        assert len(calls) == 1


def test_agy_deferrals_surface_through_capture_status(tmp_path):
    config = tmp_path / "providers.toml"
    config.write_text("[providers.agy]\ncapture_enabled = true\n[providers.hermes]\ncapture_enabled = false\n")
    home = tmp_path / "agy"
    inc = home / "brain" / "conv-inc" / ".system_generated" / "logs" / "transcript_full.jsonl"
    inc.parent.mkdir(parents=True)
    inc.write_text('{"step_index":0', encoding="utf-8")

    root = tmp_path / "local"
    sync_once(root, tmp_path / "absent", "device", agy_home=home, providers_config=config,
              max_bytes=100000, reserve_bytes=0)
    status = capture_status(root)["providers"]["agy"]
    assert status["status"] == "partial"
    assert status["counts"] == {"deferred": 1}
    assert status["deferrals"] == {"incomplete_transcript": 1}

    # Verify locked summary DB deferral reason also surfaces in status.
    db_path = create_summaries_db(home, rows=[])
    locker = sqlite3.connect(db_path, timeout=0.25)
    try:
        locker.execute("BEGIN EXCLUSIVE")
        sync_once(root, tmp_path / "absent", "device", agy_home=home, providers_config=config,
                  max_bytes=100000, reserve_bytes=0)
    finally:
        locker.rollback()
        locker.close()
    locked_status = capture_status(root)["providers"]["agy"]
    assert locked_status["deferrals"] == {"summary_unavailable": 1}
