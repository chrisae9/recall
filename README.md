# Recall

Search your coding conversations from any MCP client. Open the exact revision
behind a result, even after the conversation changes.

[Install Recall](docs/agent-install.md) · [Try a sample session](docs/quickstart.md) · [Incremental uploads](docs/usage.md#incremental-raw-uploads)

![Architecture: a coding agent retrieves cited history through Recall over MCP. Per-device capture and durable upload queues sync sessions to a shared primary; an optional embedding server and read-only replica support semantic search and failover.](docs/overview.svg)

Recall captures Codex, Pi, Hermes and Antigravity (`agy`) conversations in the background.
Register `recall` as an MCP server to search history, expand a citation with
`context` and check coverage with `status`.

- **Local mode** keeps the catalog on one machine. Keyword search works offline.
- **Shared mode** combines evidence from authorized devices on a single primary.
  Durable queues survive outages. With chunked raw archival enabled, devices
  send only missing chunks of changed transcripts.
- **Optional semantic search** combines embeddings with keyword matches. Filter
  by project, session, role or time. Capture keeps working if the model is down.

```sh
git clone https://github.com/chrisae9/recall.git
cd recall
uv sync --locked --no-dev --extra mcp
uv run --no-sync recall --help
```

Existing installations can keep their catalogs, service names and queues.
The Python distribution and compatibility command remain `session-search`.
To update an older Git checkout, run
`git remote set-url origin https://github.com/chrisae9/recall.git` or use the
equivalent SSH URL.

For remote use, keep the service behind Tailscale or an equivalent private
network; do not expose it directly to the public internet. Private networking
does not replace HTTPS or Recall device authentication.

| Reference | Contents |
| --- | --- |
| [Architecture](docs/architecture-rendered.md) | Capture, storage, retrieval, and service boundaries |
| [Evaluation](docs/retrieval-evaluation.md) | Ranking experiments, results, and limitations |
| [Setup](docs/agent-install.md) | Installation and background capture, carried out by an agent |
| [Development](CONTRIBUTING.md) | Code layout and checks |

Development version · macOS / Linux · Python 3.11+ · Apache-2.0

[Implementation status](docs/implementation.md) · [Documentation](docs/README.md) · [Provenance](docs/provenance.md)
