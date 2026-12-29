import asyncio
import json
import sqlite3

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
