# FAISS RAG Chatbot

![Build status placeholder](https://img.shields.io/badge/build-local_tests_passed-lightgrey)
![License placeholder](https://img.shields.io/badge/license-not_specified-lightgrey)
![Version placeholder](https://img.shields.io/badge/version-unreleased-blue)

A semantic document retrieval service with FAISS Top-K search, Redis-backed asynchronous ingestion, and an optional retrieval-augmented answer generator.

## Overview

Upload PDFs or text files, track their indexing jobs, and search their contents through a REST API or Streamlit interface. Local embeddings avoid paid API calls for indexing and retrieval. An optional OpenAI-compatible language model can generate answers from the retrieved passages.

The repository also includes an independent group chat application in `groupchat_app_src/` and the original LangChain PDF prototype in `embedding/legacy_app.py`.

## Features

- Local BGE-small ONNX document and query embeddings.
- FAISS Top-K cosine similarity search, with source filenames and chunk identifiers.
- Asynchronous PDF and text ingestion with job-status endpoints.
- Independent ingestion and indexing workers coordinated through Redis Streams.
- Content-addressed jobs and idempotent document commits.
- Recovery of unacknowledged work, bounded retries, and a dead-letter stream.
- Atomic, versioned FAISS snapshots with stale-publication protection.
- Query microbatching, within-batch deduplication, and a bounded embedding cache.
- Optional answer generation with retrieved passages supplied as numbered sources.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit or HTTP client] --> API[FastAPI]
    API --> Q[Redis ingestion stream]
    Q --> W[Ingestion workers]
    W --> E[PDF extraction and local embeddings]
    E --> R[Redis documents and indexing stream]
    R --> I[Indexing worker]
    I --> S[Atomic FAISS snapshot in Redis]
    S --> API
    API --> L[Optional answer-generation model]
```

Ingestion workers can run as separate processes or on different hosts that share the same Redis instance and namespace. The indexing worker builds a complete snapshot and publishes it only if its lock and document revision are still valid. API processes load the latest snapshot when handling searches.

The recorded tests use separate processes on one machine; multi-host deployment has not been benchmarked.

## Tech Stack

| Component | Technology |
| --- | --- |
| API | Python, FastAPI, Uvicorn |
| Embeddings | FastEmbed, ONNX Runtime, `BAAI/bge-small-en-v1.5` |
| Vector search | FAISS `IndexFlatIP` over normalized 384-dimensional vectors |
| Queue and shared state | Redis Streams, hashes, atomic Lua operations |
| PDF extraction | pypdf |
| Interface | Streamlit |
| Optional generation | OpenAI-compatible chat-completion endpoint |
| Tests | pytest, HTTPX, NumPy |

The embedding model is configurable through `RAG_EMBEDDING_MODEL`. Use a new `RAG_NAMESPACE` when changing models to avoid mixing incompatible representations.

## Prerequisites

For the container workflow:

- Docker with Docker Compose.
- Internet access for package installation and the initial embedding model download.

For local development and testing:

- Python 3.12.
- Redis 6.2 or later and a `redis-server` executable.
- The dependencies in `requirements-rag.txt` or `requirements-test.txt`.

An OpenAI API key is not required for retrieval. Answer generation requires a separately configured model server or provider.

## Installation

Replace `<repository-url>` with your clone URL:

```bash
git clone <repository-url> rag-chatbot-faiss
cd rag-chatbot-faiss
```

Create your configuration:

```bash
cp rag.env.example .env
```

Start the service with two ingestion workers:

```bash
docker compose -f compose.rag.yml up --build --scale ingest=2 -d
```

The first startup downloads the embedding model. Open the API documentation after initialization completes:

- [API documentation](http://localhost:8010/docs)
- [Health endpoint](http://localhost:8010/health)

The Compose stack persists Redis data and downloaded models in named volumes. The API binds to the host's loopback interface by default. Set `RAG_API_KEY` in `.env` to require bearer authentication on document, job, search, and answer endpoints.

### Optional Streamlit Interface

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r embedding/requirements.txt
streamlit run embedding/app.py
```

Open [http://localhost:8501](http://localhost:8501). Upload documents, select **Submit documents**, and use **Refresh job status** until jobs report `ready`. Then ask a question to inspect matching passages.

The UI uses `RAG_API_URL`, defaulting to `http://localhost:8010`, and the same `RAG_API_KEY` as the backend. Its displayed chat transcript is session-local; search requests do not rewrite follow-up questions using conversation history.

## API Usage

The examples below assume the default local configuration without an API key. If authentication is enabled, add an `Authorization: Bearer YOUR_KEY` header.

### Submit Text

```bash
curl -X POST http://localhost:8010/documents \
  -H 'Content-Type: application/json' \
  -d '{"filename":"winter-hiking.txt","text":"On icy trails, carry traction devices such as microspikes and check avalanche conditions."}'
```

The service returns HTTP `202` with a `job_id` and `status_url`.

### Submit a PDF

```bash
curl -X POST http://localhost:8010/documents/pdf \
  -F 'file=@/path/to/document.pdf'
```

### Check Indexing Status

Replace `JOB_ID` with the returned identifier:

```bash
curl http://localhost:8010/jobs/JOB_ID
```

Job states include `queued`, `processing`, `indexing`, `ready`, `retrying`, and `failed`. Wait for `ready` before expecting a new document in search results.

### Search

```bash
curl -X POST http://localhost:8010/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"What equipment helps on frozen trails?","k":4}'
```

Results include passage text, filename, document ID, chunk ID, similarity score, index version, and an embedding-cache indicator. The default is Top-4; the API accepts `k` from 1 to 20.

### Generate an Answer

Configure an OpenAI-compatible provider in `.env`. For a host Ollama server reachable from Docker, for example:

```dotenv
RAG_LLM_BASE_URL=http://host.docker.internal:11434/v1
RAG_LLM_MODEL=llama3.2
RAG_LLM_API_KEY=
```

The provider must already be running with the selected model available. Recreate the API container after changing configuration:

```bash
docker compose -f compose.rag.yml up -d --force-recreate api
```

Request an answer:

```bash
curl -X POST http://localhost:8010/answer \
  -H 'Content-Type: application/json' \
  -d '{"query":"What equipment helps on frozen trails?","k":4}'
```

The model receives retrieved passages and is instructed to cite numbered sources. Generated claims and citations still require checking. This endpoint returns HTTP `503` if a generation provider is not configured. Generation latency is separate from the retrieval benchmarks.

## Tests and Measured Performance

Recorded on December 14, 2026, using a warm local embedding model, one API process, two ingestion workers, one indexing worker, and Redis on the same machine:

| Measurement | Result |
| --- | --- |
| Corpus | 76 documents and chunks: 12 labeled topic documents and 64 office-record distractors |
| Ingestion distribution | 38 documents per ingestion worker |
| Retrieval quality smoke test | Recall@4: 100%; MRR@4: 0.917 over 12 questions |
| Serial search, including embedding and HTTP | 12.7 ms p95 with query caching disabled |
| Uncached load: 500 established clients, 3 rounds | 1,500 valid relevant responses; zero errors; 937 ms p95 |
| Warm-cache load: same workload | 1,500 valid relevant responses; zero errors; 145 ms p95 |
| Regression suite | 13 tests passed |

The load workload repeats 12 question templates. With caching disabled, identical queries within a microbatch still share an embedding computation. The warm-cache run has 1,500 embedding-cache hits. Connection setup, model downloads, document ingestion, and answer generation are outside the timed search workload.

Initial simultaneous connection-creation stress runs failed on this Mac. The passing load runs use preestablished connections and demonstrate request concurrency, not cold TCP connection capacity. These small local measurements do not establish a production SLO or performance on arbitrary corpora.

See [methodology and reproduction commands](benchmarks/README.md), [uncached results](benchmarks/results/semantic-uncached.json), [cached results](benchmarks/results/semantic-cached.json), and [test results](benchmarks/results/semantic-tests.xml).

## Project Structure

| Path | Purpose |
| --- | --- |
| `rag_service/api.py` | Upload, job-status, search, and optional answer endpoints |
| `rag_service/worker.py` | Independent ingestion and indexing worker entry points |
| `rag_service/embedding.py` | Local document and query embeddings |
| `rag_service/store.py` | Redis job storage, streams, and atomic publication operations |
| `rag_service/search.py` | Snapshot loading, microbatching, caching, and FAISS search |
| `embedding/app.py` | Streamlit client for the retrieval API |
| `embedding/legacy_app.py` | Original standalone LangChain/OpenAI PDF chatbot |
| `groupchat_app_src/` | Separate AI group chat and Android web wrapper |
| `tests/` | Correctness and integration tests |
| `benchmarks/` | Fixtures, load runners, methodology, and reports |
| `compose.rag.yml` | Redis, API, and worker services |

## Development

Install the recorded test environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
```

Run the tests with Redis available on your executable search path:

```bash
python -m pytest -q -p no:capture
```

The integration harness starts an isolated Redis instance, API server, and workers. It does not use your application database. Set `REDIS_SERVER` if the executable is elsewhere and `FASTEMBED_CACHE_PATH` to reuse a downloaded model. Redis integration tests are skipped when no server executable is available.

View container logs or stop the application:

```bash
docker compose -f compose.rag.yml logs -f api ingest index
```

```bash
docker compose -f compose.rag.yml down
```

## Limitations

- Scanned PDFs need OCR, which is not implemented.
- Indexing rebuilds the complete snapshot; incremental updates, deletion, and large-corpus scaling remain future work.
- Source documents, vectors, jobs, and stream entries are retained in Redis without automatic retention cleanup.
- The default service uses one shared corpus per namespace; per-user access control is not implemented.
- Search and answer quality depend on extraction, chunking, model choice, and source quality. The 12-question smoke test is not a general accuracy evaluation.
- The full Docker deployment, multi-host workers, and an external answer-generation model have not been exercised in the recorded test run.

## License

No license file is included. Add a `LICENSE` file and update the license badge once a license has been selected.
