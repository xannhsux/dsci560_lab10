# Test and Benchmark Evidence

## Current Semantic Retrieval Service

The new service uses BGE-small ONNX query/document embeddings, FAISS cosine similarity, and separate Redis-backed ingestion/indexing workers. The benchmark calls the actual `POST /search` endpoint over HTTP.

The current reports were generated on December 14, 2026. These measurements apply to the upgraded code and do not verify deployment or testing during the original project dates.

| Measurement | Query cache disabled | Warm query cache |
| --- | --- | --- |
| Documents / chunks | 76 / 76 | 76 / 76 |
| Ingestion worker distribution | 38 / 38 | 38 / 38 |
| Serial first-query p95 | 12.74 ms | 12.02 ms |
| Concurrent clients | 500 | 500 |
| Rounds / requests | 3 / 1,500 | 3 / 1,500 |
| Valid, relevant responses | 1,500 | 1,500 |
| Recorded errors | 0 | 0 |
| Embedding cache hits | 0 | 1,500 |
| Load p50 | 558 ms | 121 ms |
| Load p95 | 937 ms | 145 ms |
| Load p99 | 992 ms | 148 ms |
| Throughput | 482 requests/s | 2,542 requests/s |

Raw reports:

- [Uncached semantic API](results/semantic-uncached.json)
- [Cached semantic API](results/semantic-cached.json)
- [Regression tests](results/semantic-tests.xml)

## Workload and Quality Checks

The checked-in corpus has 12 hand-authored topic documents, one relevant document per labeled question, and 64 office-inventory distractors. Each document fits in a single chunk. The 12 smoke questions achieve Recall@4 of 1.0 and mean reciprocal rank at 4 of 0.917.

This is a small deterministic smoke evaluation, not an independent benchmark or a general semantic-accuracy claim. Source filenames and full ranked results appear in the raw reports.

The load test repeats the 12 questions across three synchronized rounds of 500 client tasks. Every successful response must contain the expected document in its Top-4 results. The uncached run includes local query embedding; repeated text within a single microbatch is deduplicated. The cached run first warms all 12 question embeddings during the serial evaluation.

No test model, random-vector substitute, paid API, or canned search response is used in this semantic benchmark.

## Connection Setup and Earlier Failures

Initial cold-connection burst runs recorded connection and read errors. The local Redis startup log also reported a kernel TCP backlog cap of 128. These runs do not establish successful cold-connection capacity; the backlog observation alone does not prove the cause of every error.

The final runner establishes one HTTP connection per client in bounded groups before starting the timed requests. It then issues 500 requests concurrently over those connections. The passing results therefore measure concurrent request handling with established connections, rather than 500 simultaneous connection handshakes.

The [initial burst report](results/semantic-initial-burst.json) and [second burst report](results/semantic-second-burst.json) are retained for transparency. They used earlier code before query deduplication and asynchronous authorization changes; direct latency comparisons with the final implementation would conflate several changes.

## Environment and Scope

- One API process, two ingestion worker processes, one indexing worker process, and one Redis process run on the same macOS ARM64 host.
- Redis 8.12.2 was used for local tests; the container configuration specifies Redis 7.4 and has not been run here.
- Query embeddings are produced by `BAAI/bge-small-en-v1.5` through FastEmbed and ONNX Runtime, using two model threads.
- The API uses normalized 384-dimensional embeddings and FAISS `IndexFlatIP`.
- External model downloads, connection setup, ingestion, and LLM answer generation are outside the search timing.
- The recorded response times include HTTP request handling, batching/queueing, snapshot checks, FAISS search, and query embeddings on cache misses.
- A warmed model is not a warmed query cache. The reports distinguish these conditions explicitly.
- Three local bursts do not establish sustained production capacity, a latency SLO, or performance for 500 distinct questions on a large corpus.
- The architecture supports network-separated workers via Redis; only same-host multiprocess execution was tested.

## Reproduce

Use Python 3.12 and install Redis 6.2 or later. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pytest -q -p no:capture
```

If Redis is not on your executable search path:

```bash
export REDIS_SERVER=/absolute/path/to/redis-server
```

Optionally reuse an existing model cache:

```bash
export FASTEMBED_CACHE_PATH=/absolute/path/to/model-cache
```

Run the two load conditions separately:

```bash
python -m benchmarks.semantic --concurrency 500 --rounds 3 --cache-size 0 --output benchmarks/results/semantic-uncached.json
```

```bash
python -m benchmarks.semantic --concurrency 500 --rounds 3 --cache-size 512 --output benchmarks/results/semantic-cached.json
```

The recorded environment required disabling pytest's capture plugin because the host Python `readline` extension crashed during capture initialization:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:capture -p no:cacheprovider --junitxml=benchmarks/results/semantic-tests.xml
```

The harness creates a temporary Redis instance and unique namespace, launches real API/worker processes, and stops them afterward. It does not access the application's live database. The first run may download the public embedding model.

## Regression Coverage

The 13 tests cover:

- Group chat API/frontend routing, registration, login, invalid credentials, protected writes, and persisted reads.
- FAISS ranking against brute-force NumPy distances.
- Text chunk boundaries and invalid overlap settings.
- Retrieval API authentication, input validation, missing index, and disabled generation.
- Semantic retrieval of the labeled source documents.
- Duplicate submission and duplicate stream delivery without duplicate indexing.
- Valid PDF extraction and source metadata.
- Malformed PDF retry exhaustion and failed status.
- Recovery of unacknowledged queue messages after a simulated consumer crash.
- Rejection of stale index publication when the document revision changes.
- Rejection of mixed embedding models within one namespace.
- Bounded query-embedding cache reuse and eviction.

The optional external generation endpoint is not integration-tested against a real provider. The Streamlit UI is syntax-checked; a browser session is not part of this evidence.

## Earlier Baseline

The [earlier local report](results/local.json) measured FAISS-only search over 10,000 synthetic vectors and a separate SQLite-backed group-chat read endpoint. It remains a baseline, not a measurement of the new semantic API. Its [original four-test report](results/tests.xml) is also retained.

## Resume Wording Supported by This Upgrade

> Built a semantic retrieval backend with local ONNX embeddings and FAISS Top-K search, plus a Redis-backed asynchronous ingestion and indexing pipeline with independently runnable workers.

> Validated 1,500 semantic search requests across three 500-client local load-test rounds with zero errors and 937 ms p95 latency, using established connections and a 76-document corpus.

If space is limited, keep the test scope in linked project documentation. Do not attribute the new implementation or December 2026 measurements to an earlier project period without separate historical evidence.
