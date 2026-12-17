# Recall

![Architecture: a coding agent retrieves cited history through Recall over MCP. Per-device capture and durable upload queues sync sessions to a shared primary; an optional embedding server and read-only replica support semantic search and failover.](docs/overview.svg)

Recall searches previous Codex, Pi, and Hermes conversations through MCP.
Register the server as `recall` to use its `search`, `context`, and `status` tools.
The original `session-search` command remains available for existing jobs.
It captures session history in the background and returns excerpts with citations
to the original conversation. I built it so my agent can refer to earlier work
across sessions.

The implementation uses Python and SQLite, with keyword search and optional
embeddings. Capture and keyword retrieval work independently of the embedding
model. Citations identify immutable revisions; filters scope results by project,
session, role, and time. It runs locally or as an authenticated shared service. In shared mode, each device
captures its own sessions and queues uploads to one primary; agents search the
combined history. This syncs searchable evidence, not native Codex session lists.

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
