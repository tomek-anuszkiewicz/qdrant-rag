# Qdrant Vector Database & Persistent RAG Service

This directory contains the Docker Compose configuration for the [Qdrant](https://qdrant.tech/) vector database, vector storage, and the central `rag_qdrant` service for semantic search, documentation indexing, a REST API, and an MCP server.

Agent instructions are in [AGENTS.md](AGENTS.md). The local preflight check and optional Git hook are documented in [tools/harness/README.md](tools/harness/README.md).

---

## 1. System architecture

```text
rag_qdrant CLI ── HTTP/JSON ──┐
                              ├── service process (127.0.0.1:6335) ── Qdrant Docker (127.0.0.1:6333)
MCP client ── Streamable HTTP ┘       │
                                      └── FastEmbed model and index state in RAM/VRAM
```

- **One background process**: Keeps the embedding model (`BAAI/bge-base-en-v1.5`, with CUDA/CPU acceleration) and Qdrant client in memory.
- **Two interfaces**:
  1. Local HTTP/JSON REST API for the thin `rag_qdrant` CLI client.
  2. MCP server (Streamable HTTP / SSE) at `/mcp` for AI agents.
- **Thin CLI client**: Does not load the model or heavy libraries for every request. Search response time dropped from ~2.1 s to ~0.15–0.20 s. The client can start a standalone service on demand. Compose mode uses explicit service startup.

---

## 2. Security and ports

1. **Network isolation (loopback only)**:
   - Qdrant listens only on `127.0.0.1:6333` (REST) and `127.0.0.1:6334` (gRPC).
   - The `rag_qdrant` service listens only on `127.0.0.1:6335`.
2. **Qdrant API key**:
   - The Qdrant container requires `QDRANT__SERVICE__API_KEY`, loaded from `.env`.
   - Requests without the key to `http://127.0.0.1:6333/collections` return HTTP 401 Unauthorized.
3. **RAG service authentication**:
   - All data endpoints (REST and `/mcp`) require an authorization token (`Authorization: Bearer <TOKEN>` or `?token=<TOKEN>`).
   - An admin token and locally configured client profiles define permitted search sources, indexing sources, and directories.
4. **DNS rebinding protection**:
   - The service validates the `Host` and `Origin` headers. Requests with foreign values, such as browser-based attack attempts, return HTTP 403 Forbidden.

---

## 3. Configuration (`.env`)

Create a local `.env` file (ignored by `.gitignore`):

```bash
# Qdrant Docker
QDRANT_API_KEY=your-random-qdrant-api-key
QDRANT_URL=http://127.0.0.1:6333

# rag-qdrant service
RAG_SERVICE_HOST=127.0.0.1
RAG_SERVICE_PORT=6335

# Authentication tokens
RAG_ADMIN_TOKEN=random-token-for-cli-and-admin
RAG_CLIENT_PROFILES_JSON=[{"name":"project-reader","token":"random-reader-token","allowed_search_sources":["project-a"]}]

# Shared local collection state
RAG_CANONICAL_INDEX_JSON=../rag_index.json
```

Add one object per client to `RAG_CLIENT_PROFILES_JSON`. Each object has only a unique name, token, and allowed_search_sources list. Client profiles can search but cannot index or stop the service. The list and tokens stay in the ignored local .env file. Use a wildcard source only when that client should search every source. RAG_ADMIN_TOKEN is the separate local CLI credential for indexing and service administration.

---

## 4. Managing Qdrant

Run these commands from the project root:

```powershell
# Start the database in the background
docker compose up -d qdrant

# View container logs
docker compose logs -f

# Check readiness
curl http://127.0.0.1:6333/readyz

# Stop the database and retain its network and storage
docker compose stop qdrant
```

---

### Compose-managed RAG service

The optional `rag` service runs as `rag-qdrant` in the `qdrant` Compose project
alongside the database. It exposes the shared HTTP and MCP endpoint on loopback
port `6335`. Supply credentials in the private local configuration. The build
context excludes configuration, tokens, source repositories and data.

For Compose mode, configure these values in the Compose project's local settings.

- `RAG_SERVICE_MODE=compose` selects Compose lifecycle behavior for the host CLI.
- `RAG_HOST_AMIGA_ROOT` and `RAG_HOST_DEVNOTES_ROOT` are the absolute authorized
  source roots. Both container mounts are read-only. Indexing requests identify the
  matching host root and a contained scan directory with the existing CLI flags.
- `RAG_STATE_DIRECTORY` is a dedicated existing writable directory, and
  `RAG_INDEX_FILENAME` names the canonical file inside it. Copy the existing state
  byte for byte into this directory before cutover. Keep
  `RAG_CANONICAL_INDEX_JSON` set to the absolute path clients currently use for the
  canonical index. The service maps that one host path to the live writable state
  file in `RAG_STATE_DIRECTORY`. Retain the previous bytes for rollback.
- `RAG_ADMIN_TOKEN`, `RAG_CLIENT_PROFILES_JSON`, `QDRANT_API_KEY`, the collection,
  and the embedding model/dimension keep their current values. The Compose volume
  persists the container's model cache across recreation.

Verify the database is ready and free the RAG port before replacing an existing
listener. Start or stop the RAG service alone with the commands below. For an
isolated Compose project, set `RAG_CONTAINER_NAME` to a distinct container name
and override the other resources that need isolation.

```powershell
$env:COMPOSE_REMOVE_ORPHANS = 'false'
docker compose -p qdrant -f docker-compose.yml up --build -d --no-deps rag
rag_qdrant service status
rag_qdrant service stop
```

Search, status and indexing requests reuse the running service. In Compose mode they
report an offline service rather than launching a competing host process.
`rag_qdrant service start` starts the Compose service explicitly and
`rag_qdrant service stop` requires administrator credentials.
`rag_qdrant service mode` prints the configured lifecycle owner without
connecting or starting a process. Keep the database
volume and old state available during the switch. Indexing remains an explicit job.

For NVIDIA GPU acceleration, set `RAG_ACCELERATOR=cuda` in the Compose
project's local `.env` and rebuild the RAG service with the command above.
Docker must have access to the NVIDIA GPU. Compose builds a separate CUDA
image with FastEmbed and the CUDA-enabled ONNX Runtime. The default
`RAG_ACCELERATOR=cpu` selects the CPU image.
Check `/v1/ready` after startup. A `provider` value of `CUDA` confirms
the service initialized the model on the GPU.

## 5. Managing the RAG service

Standalone mode starts on demand. In Compose mode, start the service explicitly and use the same status and stop commands:

```powershell
# Service status
rag_qdrant service status

# Start manually in the background
rag_qdrant service start

# Stop the service
rag_qdrant service stop
```

---

## 6. MCP server for AI agents

The service exposes an MCP server at:
`http://127.0.0.1:6335/mcp?token=<RAG_ADMIN_OR_PROFILE_TOKEN>`

### MCP tools:
- `search(query: str, sources: Optional[str] = None, limit: int = 5)`: Semantic documentation search within the profile's permissions.
- `status()`: Database status, the `projects_docs` collection, and vector count.
- `list_sources()`: Actual sources, unique file counts, and point counts read from Qdrant.
- `index(path: str, repo_root: str, source: str)`: Incremental directory indexing with an absolute scan directory and repository root (requires write permission). Document identity is relative to `repo_root`; see the [indexing contract](rag-qdrant/README.md#3-indexing-a-directory).

### Configuration in `mcp_config.json`:

For clients supporting SSE/HTTP transport:
```json
{
  "mcpServers": {
    "qdrant-rag": {
      "url": "http://127.0.0.1:6335/mcp?token=YOUR_PROFILE_TOKEN",
      "transport": "sse"
    }
  }
}
```

For existing MCP adapters that launch the CLI: Existing `rag_qdrant.bat` and `rag_qdrant.ps1` commands continue to work, with queries running 10–20 times faster through the persistent service.

---

## 7. Directory structure

```
.
├── README.md                 # This documentation
├── docker-compose.yml        # Qdrant container configuration, bound to 127.0.0.1
├── .env                      # Local configuration and secrets (ignored by Git)
├── rag_index.json            # Shared index state file
├── qdrant_storage/           # Persistent bind-mounted Qdrant data
└── rag-qdrant/               # Service and CLI package
    ├── bin/                  # rag_qdrant.bat and rag_qdrant.ps1 launchers
    ├── rag_qdrant/           # core, service, client, cli, security implementation
    └── tests/                # Unit and contract regression tests
```
