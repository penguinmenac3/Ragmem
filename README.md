# ragmem: local files and memories for agents

## Run

Install the Python dependencies with [uv](https://docs.astral.sh/uv/):

    uv sync

Install llama.cpp using its official installer or download a binary from
[GitHub Releases](https://github.com/ggml-org/llama.cpp/releases):

    curl -LsSf https://llama.app/install.sh | sh

Start the local server with the EmbeddingGemma 2 GGUF model:

    llama serve -hf ggml-org/embeddinggemma-2-GGUF --embedding --pooling mean \
      --port 9931 --batch-size 4096 --ubatch-size 4096 --alias embeddinggemma-2

The server downloads the model on first start. Keep it running, then start ragmem in another
terminal:

    uv run ragmem config.toml

The default `llama_cpp_url` in `config.toml` points to this local server. This uses llama.cpp
for inference; ragmem does not need CUDA or Transformers. The GGUF repository includes its
multimodal projector, which llama.cpp loads for image embeddings.

### Run llama.cpp as a boot service (Ubuntu)

The user-level systemd unit in `systemd/user/llama-cpp.service` runs llama.cpp's model router
on `127.0.0.1:9931`, the URL configured for ragmem. It reads model presets from
`~/.config/llama-cpp/models.ini`.

Create the model catalog. This preset loads EmbeddingGemma at startup and uses the
`embeddinggemma-2` model ID expected by ragmem:

```sh
mkdir -p ~/.config/llama-cpp
cat > ~/.config/llama-cpp/models.ini <<'EOF'
version = 1

[*]
dedup-cache-models = true

[embeddinggemma-2]
embeddings = 1
pooling = mean
batch-size = 4096
ubatch-size = 4096
hf-repo = ggml-org/embeddinggemma-2-GGUF:Q8_0
load-on-startup = true
EOF
```

Install and start the user service from the project directory:

```sh
mkdir -p ~/.config/systemd/user
cp systemd/user/llama-cpp.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now llama-cpp.service
sudo loginctl enable-linger "$USER"
```

Lingering allows the service to start at boot without an interactive login. Check the service
and model list with `systemctl --user status llama-cpp.service` and
`curl http://127.0.0.1:9931/models`. View logs with
`journalctl --user -u llama-cpp.service`.

To add a model, add a section to `~/.config/llama-cpp/models.ini`. The section name is the
model ID clients request. Use `hf-repo` for a Hugging Face GGUF, or `model` for a local GGUF
path; add any model-specific llama.cpp options. For example:

```ini
[my-model]
hf-repo = organization/model-GGUF:Q4_K_M
ctx-size = 8192
```

Restart the service after editing the catalog with
`systemctl --user restart llama-cpp.service`. Models load on demand unless their section sets
`load-on-startup = true`; the router defaults to four concurrently loaded models.

Text chunking can be tuned in `config.toml` with `chunk_size` (default `1500`) and
`chunk_overlap` (default `200`), both measured in characters. The overlap must be non-negative
and smaller than the chunk size. These settings apply to text documents and memories. Excel
workbooks are indexed as separate per-sheet Markdown-like tables, grouped by rows up to
the `chunk_size` target; each chunk repeats the sheet name and column headers, and skips empty
rows/cells. Excel chunks use row boundaries rather than character overlap. Existing spreadsheets
are reindexed once when this extraction format is introduced. Embedded base64 image data in
Markdown files is replaced with a short placeholder before chunking. Parser and chunker
fingerprints are stored per file; bump the relevant entry in `PARSER_VERSIONS` or
`CHUNKER_VERSIONS` in `ragmem/ingest.py` when its behavior changes. The next sync reprocesses only
files with a changed fingerprint, leaving unchanged formats alone.

The vector index stores model-specific embeddings. When switching from the previous
Transformers/CUDA embedder, use a fresh `data_dir` in `config.toml` so files are re-indexed;
the existing index is left untouched.

The live indexing status page is available at `http://127.0.0.1:8765/status/live`. It shows memory
and document totals, document/image counts by file type, file-based indexing progress, the active
file and its completed/total chunk count, and a rough ETA. Failed files can be expanded to view
their paths and error messages. Updates stream to the page using server-sent events; the JSON
status endpoint remains available at `/status`. Status streams close when the server shuts down,
and the page reloads after reconnecting so it picks up frontend changes.

## Vector view

h-NNE projection in 2D or 3D, coloured by folder (subfolders share a hue range). Switch
between chunk points and document points; document points average the chunk embeddings after
trimming the most dissimilar 10% for each document. Click a point for a movable preview, with
next/previous navigation for multi-chunk documents. Drag to pan and scroll to zoom. Type a query
to place it in the map; its true nearest neighbours are highlighted while other points fade.
Only the top 10 unique matches stay at full opacity and appear in the result list; other points
retain their group colors but are faded. The selected chunk keeps its color and gets a prominent
double ring. Close the preview to clear the query and restore the full map. Trust highlighted
neighbours over on-screen distance: projections distort, and queries, text and page images may sit
in separate regions. Refresh after the index changes. Any local process can read previews.

## Agent (MCP, streamable HTTP)

URL: `http://127.0.0.1:8765/mcp`, for example:

    claude mcp add --transport http ragmem http://127.0.0.1:8765/mcp

Tools: `retrieve` (memories = include / exclude / only; documents and images toggles,
path_prefix, tags) and `read`. There is no store tool.

## Harness (REST)

    curl -X POST http://127.0.0.1:8765/memories -H "Content-Type: application/json" \
      -d '{"text":"User prefers uv over pip","tags":["preference"],"source":"conv-42","key":"pref-packaging"}'
    curl http://127.0.0.1:8765/memories
    curl -X DELETE http://127.0.0.1:8765/memories/<id>
    curl http://127.0.0.1:8765/status

`key` makes writes idempotent: the same key overwrites, so corrections don't pile up.

Send one self-contained fact or decision per memory, not raw transcripts. At the end of a
session, have the harness ask its model: "List durable facts, preferences and decisions from
this conversation, one per item, understandable on its own", then POST each.

## Security

- Listens on localhost only. Any local process can search, and can write memories.
- Set `RAGMEM_STORE_TOKEN` for the server and harness (not the agent) and send
  `Authorization: Bearer <token>`. An agent with shell access then can't write via curl
  unless it can read that token.
- Hidden files and common secret file names are skipped. Check your folders anyway: whatever
  is indexed, the agent can read, and a cloud-hosted agent model will receive it.

## Limits

- Vectors are on disk in LanceDB. Search is exact up to 50k chunks, then uses an IVF-PQ
  approximate index, built and updated automatically.
- PDFs are embedded as page images (no OCR, nothing rendered is kept). `read` re-renders the
  page from the file and adds its text layer if it has one. Exact terms, names and numbers
  may be harder to find in page images than in text.
- Indexing page images is compute-heavy; llama.cpp can use available hardware acceleration.
- Images inside other documents are ignored; no audio or video yet.

## Test

    uv run python -m unittest discover tests
