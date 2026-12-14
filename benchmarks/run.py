"""Reproducible synthetic FAISS search and local HTTP read-load measurements."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import faiss
import httpx
import numpy as np

from benchmarks.common import running_api

def summary(samples):
    return {"p50_ms": float(np.percentile(samples, 50)),
            "p95_ms": float(np.percentile(samples, 95)),
            "p99_ms": float(np.percentile(samples, 99)),
            "max_ms": float(max(samples))}

def retrieval_benchmark():
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(10000, 384)).astype("float32")
    faiss.normalize_L2(vectors)
    # One thread makes CPU measurements reproducible and avoids small-query oversubscription.
    faiss.omp_set_num_threads(1)
    index = faiss.IndexFlatL2(384)
    start = time.perf_counter()
    index.add(vectors)
    index_ms = (time.perf_counter() - start) * 1000
    # A perturbed document vector should retrieve the source as the nearest neighbor.
    queries = vectors[:200].copy() + rng.normal(0, 0.001, size=(200, 384)).astype("float32")
    faiss.normalize_L2(queries)
    index.search(queries[:1], 4)
    latencies = []
    correct = 0
    for i, query in enumerate(queries):
        start = time.perf_counter()
        _, neighbors = index.search(query.reshape(1, -1), 4)
        latencies.append((time.perf_counter() - start) * 1000)
        correct += int(neighbors[0, 0] == i)
    return {"scope": "FAISS only; synthetic normalized vectors, not PDF semantic quality or end-to-end RAG",
            "index": "IndexFlatL2", "vectors": 10000, "dimensions": 384, "k": 4,
            "queries": 200, "threads": 1, "index_build_ms": index_ms,
            "source_neighbor_top1_accuracy": correct / 200,
            "all_searches_under_1_second": max(latencies) < 1000, **summary(latencies)}

async def read_load(base_url, concurrency, rounds):
    statuses = Counter()
    errors = Counter()
    latencies = []
    valid = 0
    peak_active = 0
    active = 0
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=30, trust_env=False) as client:
        # Preflight creates an authenticated account and one persisted row; timed requests are reads only.
        response = await client.post("/api/signup", json={"username": "load_user", "password": "load-test-password"})
        response.raise_for_status()
        headers = {"Authorization": "Bearer " + response.json()["token"]}
        response = await client.post("/api/messages", json={"content": "Benchmark fixture"}, headers=headers)
        response.raise_for_status()
        fixture_id = response.json()["id"]
        async def request(gate):
            nonlocal active, peak_active, valid
            await gate.wait()
            active += 1
            peak_active = max(peak_active, active)
            started = time.perf_counter()
            try:
                result = await client.get("/api/messages?limit=50")
                statuses[str(result.status_code)] += 1
                if result.status_code == 200 and any(m["id"] == fixture_id for m in result.json()["messages"]):
                    valid += 1
                else:
                    errors["invalid response"] += 1
            except Exception as exc:
                errors[type(exc).__name__] += 1
            finally:
                latencies.append((time.perf_counter() - started) * 1000)
                active -= 1
        started = time.perf_counter()
        for _ in range(rounds):
            gate = asyncio.Event()
            tasks = [asyncio.create_task(request(gate)) for _ in range(concurrency)]
            gate.set()
            await asyncio.gather(*tasks)
        duration = time.perf_counter() - started
    total = concurrency * rounds
    return {"scope": "Loopback HTTP GET /api/messages, one seeded message; excludes LLM, writes under load, and WebSockets",
            "scheduled_clients": concurrency, "peak_client_requests_in_flight": peak_active,
            "rounds": rounds, "total_requests": total, "valid_responses": valid,
            "status_counts": dict(statuses), "errors": dict(errors),
            "duration_seconds": duration, "requests_per_second": total / duration,
            "passed": valid == total and not errors, **summary(latencies)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, default=500)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/local.json"))
    args = parser.parse_args()
    if args.concurrency < 1 or args.rounds < 1:
        parser.error("concurrency and rounds must be positive")
    result = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "environment": {"platform": platform.platform(), "processor": platform.processor(),
                              "python": platform.python_version(), "database": "isolated temporary SQLite",
                              "server_workers": 1,
                              "packages": {n: importlib.metadata.version(n) for n in
                                           ["faiss-cpu", "numpy", "fastapi", "uvicorn", "sqlalchemy", "httpx"]}},
              "retrieval": retrieval_benchmark()}
    with running_api() as base_url:
        result["api"] = asyncio.run(read_load(base_url, args.concurrency, args.rounds))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["api"]["passed"] or result["retrieval"]["source_neighbor_top1_accuracy"] != 1:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
