# Browser-Native RAG Retrieval Layer

A production-shaped prototype of a **fully local RAG retrieval system** for real-time transcription apps. Every piece of the retrieval pipeline — embedding and vector search — runs **entirely in the browser** with zero network calls at query time.

![Browser RAG Demo](docs/full-demo.png)

## What Is This?

Most RAG (Retrieval-Augmented Generation) systems call out to hosted embedding APIs and vector databases at query time. This project flips that model: embeddings and search happen **locally in the browser** using WebGPU-accelerated inference and in-memory vector search.

The system has two phases:

1. **Offline indexing (Node.js)** — A CLI script reads transcript chunks from JSONL files, generates sentence embeddings via [Transformers.js](https://huggingface.co/docs/transformers.js), builds an [HNSW](https://arxiv.org/abs/1603.09320) approximate nearest neighbor index, and exports portable artifacts (embeddings, metadata, index file).

2. **Browser runtime (Vite + TypeScript)** — The web app loads the pre-built artifacts, caches them in IndexedDB, and uses [Transformers.js with WebGPU](https://huggingface.co/docs/transformers.js/guides/webgpu) to compute query embeddings on the fly. Vector search runs via brute-force cosine similarity (with an HNSW upgrade path), all inside a Web Worker to keep the UI responsive.

**This is retrieval only** — no LLM generation. The embedding model is swappable and independent from any generation model you might pair it with downstream.

### Key Properties

- **No network calls during retrieval** — artifacts are cached in IndexedDB; the embedding model is cached by the browser
- **WebGPU-accelerated** — uses the GPU for embedding inference when available, falls back to WASM
- **Web Worker isolation** — all heavy work (model inference + search) runs off the main thread
- **18ms query latency** — after warmup, embedding + search takes ~18ms on Apple Silicon
- **Model-agnostic** — swap any ONNX sentence-transformer model without code changes

## Getting Started

### Prerequisites

- **Node.js 20+** and **npm 10+** (`brew install node` on macOS)
- **Chrome 120+** recommended (best WebGPU support)

### 1. Clone and install

```bash
git clone https://github.com/davidbmar/browser-RAG-retrieval-realtime-night-index-transformersjs-webgpu-web-app-vite-typescript.git
cd browser-RAG-retrieval-realtime-night-index-transformersjs-webgpu-web-app-vite-typescript

# Install indexer dependencies
cd indexer-node && npm install

# Install web app dependencies
cd ../web-app && npm install
cd ..
```

### 2. Build the search index

```bash
cd indexer-node
npm run build-index -- --input ../data --out ../artifacts
```

This reads the sample transcript (40 chunks from a simulated tech meeting), generates 384-dimensional embeddings using `all-MiniLM-L6-v2`, builds an HNSW index, and writes artifacts to `../artifacts/`.

First run downloads the model (~23MB ONNX). Subsequent runs use the cache.

### 3. Copy artifacts to the web app

```bash
cd ../web-app
mkdir -p public/artifacts
cp ../artifacts/* public/artifacts/
```

### 4. Start the dev server

```bash
npm run dev
```

Open **http://localhost:5173** in Chrome.

Wait for the green **Ready** badge (5–10s first time while the model downloads into the browser; instant on reload). Then:

- Type a question like `"How do we handle user authentication?"` and click **Search**
- Click **Play Transcript** to watch the simulated real-time transcript stream
- Adjust **Top K** to control how many results are returned

### 5. Run the tests

```bash
cd ../indexer-node
npm test
```

Runs 18 assertions: artifact integrity, embedding normalization, and semantic retrieval correctness across 3 query categories (auth, database, deployment).

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  Offline Indexing  (Node.js CLI)                        │
│                                                         │
│  JSONL chunks → validate → embed (Transformers.js)      │
│              → build HNSW index (hnswlib-node)          │
│              → export artifacts                         │
└───────────────────────┬─────────────────────────────────┘
                        │  artifacts/
                        │   ├── config.json      (index params)
                        │   ├── metadata.json    (chunk metadata)
                        │   ├── embeddings.bin   (Float32 vectors)
                        │   └── hnsw.index       (ANN index)
                        ▼
┌─────────────────────────────────────────────────────────┐
│  Browser Runtime  (Vite + TypeScript)                   │
│                                                         │
│  ┌─── Web Worker ───────────────────────────────────┐   │
│  │  1. Fetch artifacts → cache in IndexedDB         │   │
│  │  2. Load Transformers.js (WebGPU → WASM fallback)│   │
│  │  3. On query: embed → cosine search → results    │   │
│  └──────────────────────────────────────────────────┘   │
│                                                         │
│  Main thread: query UI + simulated transcript panel     │
└─────────────────────────────────────────────────────────┘
```

## Project Structure

```
├── shared/                  # Shared TypeScript types & constants
│   ├── types.ts
│   └── constants.ts
├── data/                    # Sample JSONL transcript data (40 chunks)
│   └── sample.jsonl
├── indexer-node/            # Node.js indexer CLI
│   ├── package.json
│   └── src/
│       ├── cli.ts           # CLI entry point
│       ├── validate.ts      # Chunk validation & normalization
│       ├── embed.ts         # Embedding generation (@xenova/transformers)
│       └── build-index.ts   # HNSW index construction (hnswlib-node)
├── web-app/                 # Vite + TypeScript browser app
│   ├── package.json
│   ├── vite.config.ts
│   ├── index.html
│   └── src/
│       ├── main.ts          # UI wiring
│       ├── styles.css
│       ├── lib/
│       │   ├── artifact-store.ts  # IndexedDB caching
│       │   ├── embedder.ts        # Transformers.js (WebGPU / WASM)
│       │   └── searcher.ts        # Brute-force + HNSW search backends
│       └── workers/
│           └── search.worker.ts   # Off-main-thread embed + search
├── tests/
│   └── retrieval.test.ts    # Retrieval correctness assertions
├── docs/                    # Screenshots
└── README.md
```

## CLI Reference

```bash
cd indexer-node
npm run build-index -- [options]

Options:
  --input <dir>          Input directory with JSONL files    (default: ./data)
  --out <dir>            Output artifact directory           (default: ./artifacts)
  --model <name>         HuggingFace model ID                (default: Xenova/all-MiniLM-L6-v2)
  --dim <n>              Expected embedding dimension         (default: 384)
  --max-chars <n>        Max characters per chunk            (default: 1200)
  --ef-construction <n>  HNSW efConstruction parameter       (default: 200)
  --M <n>                HNSW M parameter                    (default: 16)
```

## Swapping Embedding Models

Any sentence-transformer with an ONNX export works. Rebuild the index with a different `--model` and the browser picks it up automatically from `config.json`.

| Model | Dim | Size | Notes |
|-------|-----|------|-------|
| `Xenova/all-MiniLM-L6-v2` | 384 | 23MB | **Default.** Fast, good quality |
| `Xenova/all-MiniLM-L12-v2` | 384 | 33MB | Slightly better quality |
| `Xenova/bge-small-en-v1.5` | 384 | 33MB | Good for retrieval tasks |
| `Xenova/all-mpnet-base-v2` | 768 | 110MB | Higher quality, larger |
| `Xenova/gte-small` | 384 | 33MB | Strong multilingual support |

```bash
npm run build-index -- --model Xenova/bge-small-en-v1.5 --dim 384
cp ../artifacts/* ../web-app/public/artifacts/
```

**Important:** The same model must be used for indexing and querying.

## Performance

Measured on Apple Silicon (M1/M2/M3), Chrome, 40-chunk sample dataset.

| Metric | Value |
|--------|-------|
| First query (cold, JIT warmup) | ~650ms embed + 0.5ms search |
| Subsequent queries (warm) | **~18ms embed + 0.06ms search** |
| Model download (first visit) | ~2–5s (23MB, then cached) |
| Model load (cached) | ~500–1500ms |
| Artifact fetch (network) | ~50–100ms |
| Artifact load (IndexedDB) | ~5–10ms |

Search scales linearly with brute-force. For 50K+ vectors, enable the HNSW backend for O(log n) search.

## JSONL Input Format

Each line in a `.jsonl` file:

```json
{
  "id": "chunk-001",
  "text": "The actual transcript text for this segment.",
  "doc_id": "meeting-2025-01-15",
  "ts_start": 0,
  "ts_end": 12,
  "speaker": "Alice"
}
```

## Design Decisions

1. **Retrieval only.** Embedding model ≠ generation model. This is the retrieval layer; pair it with any LLM.
2. **Web Worker isolation.** The main thread never blocks — embedding inference and vector search both run in a dedicated worker.
3. **IndexedDB caching.** Artifacts are fetched once and cached, enabling offline / instant subsequent loads.
4. **Brute-force default.** For < 50K chunks, brute-force cosine search is fast and exact. HNSW index is exported and ready for when you need it.
5. **Consistent normalization.** Embeddings are L2-normalized at both index time and query time. Cosine similarity = dot product for unit vectors.

## License

MIT
