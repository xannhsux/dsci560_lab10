"""Measure the actual semantic API including query embedding and FAISS search."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import httpx
import numpy as np

from .rag_common import running_rag, wait_ready
from .rag_cases import CASES, corpus
from .run import summary

async def load(base_url, concurrency, rounds):
    latencies, errors, statuses = [], Counter(), Counter()
    valid, active, peak, cache_hits = 0, 0, 0, 0
    clients = [httpx.AsyncClient(base_url=base_url, timeout=120, trust_env=False,
                                 limits=httpx.Limits(max_connections=1, max_keepalive_connections=1, keepalive_expiry=120),
                                 headers={'Authorization': 'Bearer local-test-key'}) for _ in range(concurrency)]
    try:
        # Warm one connection per simulated client in bounded groups. This measures request
        # concurrency independently of this Mac's 128-connection TCP accept backlog.
        for start in range(0, concurrency, 25):
            responses = await asyncio.gather(*(client.get('/health') for client in clients[start:start + 25]))
            for response in responses:
                response.raise_for_status()
        async def request(i, client, gate):
            nonlocal valid, active, peak, cache_hits
            await gate.wait()
            active += 1
            peak = max(peak, active)
            start = time.perf_counter()
            try:
                filename, _, question = CASES[i % len(CASES)]
                response = await client.post('/search', json={'query': question, 'k': 4},
                                             headers={'X-Benchmark-Request': str(i)})
                statuses[str(response.status_code)] += 1
                if response.status_code == 200 and filename in [x['filename'] for x in response.json()['hits']]:
                    valid += 1
                    cache_hits += int(response.json().get('embedding_cache_hit', False))
                else:
                    errors['invalid_or_irrelevant_response'] += 1
            except Exception as exc:
                errors[type(exc).__name__] += 1
            finally:
                latencies.append((time.perf_counter() - start) * 1000)
                active -= 1
        start = time.perf_counter()
        for r in range(rounds):
            gate = asyncio.Event()
            tasks = [asyncio.create_task(request(r * concurrency + i, client, gate)) for i, client in enumerate(clients)]
            gate.set()
            await asyncio.gather(*tasks)
        duration = time.perf_counter() - start
    finally:
        await asyncio.gather(*(client.aclose() for client in clients))
    return {'endpoint': 'POST /search', 'scheduled_clients': concurrency, 'rounds': rounds,
            'total_requests': concurrency * rounds, 'valid_relevant_responses': valid,
            'peak_client_requests_in_flight': peak, 'errors': dict(errors), 'status_counts': dict(statuses),
            'duration_seconds': duration, 'requests_per_second': concurrency * rounds / duration,
            'embedding_cache_hits': cache_hits, 'within_batch_deduplication': True,
            'distinct_question_templates': len(CASES), 'includes_generation': False,
            'includes_embedding_on_cache_miss_only': True, 'preestablished_connections': True,
            'connection_setup_in_timing': False, **summary(latencies)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--concurrency', type=int, default=500)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--cache-size', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path('benchmarks/results/semantic.json'))
    args = parser.parse_args()
    if args.concurrency < 1 or args.rounds < 1:
        parser.error('concurrency and rounds must be positive')
    report = {'timestamp_utc': datetime.now(timezone.utc).isoformat(),
              'environment': {'platform': platform.platform(), 'python': platform.python_version(),
                              'processes': 'one API, two ingestion workers, one indexing worker, one Redis; same host',
                              'packages': {name: importlib.metadata.version(name) for name in
                                           ['fastembed', 'onnxruntime', 'faiss-cpu', 'redis', 'fastapi', 'numpy']}}}
    with running_rag(query_cache_size=args.cache_size) as service:
        client = service['client']
        docs = corpus()
        start = time.perf_counter()
        job_ids = []
        for doc in docs:
            response = client.post('/documents', json=doc)
            response.raise_for_status()
            job_ids.append(response.json()['job_id'])
        jobs = wait_ready(client, job_ids)
        report['ingestion'] = {'documents': len(docs), 'chunks': sum(int(j['chunks']) for j in jobs),
                               'elapsed_seconds': time.perf_counter() - start,
                               'worker_documents': dict(Counter(j['worker'] for j in jobs)),
                               'all_ready': all(j['state'] == 'ready' for j in jobs)}
        report['embedding_model'] = jobs[0]['model']
        report['query_cache_size'] = args.cache_size
        report['redis_version'] = service['redis'].info('server')['redis_version']
        latencies, details = [], []
        for filename, _, question in CASES:
            start = time.perf_counter()
            response = client.post('/search', json={'query': question, 'k': 4})
            response.raise_for_status()
            latencies.append((time.perf_counter() - start) * 1000)
            retrieved = [h['filename'] for h in response.json()['hits']]
            details.append({'question': question, 'expected': filename, 'retrieved': retrieved,
                            'rank': retrieved.index(filename) + 1 if filename in retrieved else None})
        report['quality'] = {'scope': '12 hand-authored smoke questions, one relevant document each, 64 office distractors',
                             'recall_at_4': sum(d['rank'] is not None for d in details) / len(details),
                             'mrr_at_4': sum(1 / d['rank'] if d['rank'] else 0 for d in details) / len(details),
                             'cases': details}
        report['serial_search'] = {'queries': len(CASES), 'includes_embedding_and_http': True,
                                   'scope': 'first search of each question; cache initially empty', 'all_under_1_second': max(latencies) < 1000,
                                   **summary(latencies)}
        report['load'] = asyncio.run(load(service['base_url'], args.concurrency, args.rounds))
        if report['load']['errors']:
            for log in service['logs']:
                log.flush()
                log.seek(0)
                print(log.read()[-6000:])
    report['passed'] = (report['quality']['recall_at_4'] == 1 and not report['load']['errors']
                        and report['load']['valid_relevant_responses'] == args.concurrency * args.rounds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'quality'}, indent=2))
    print('Recall@4:', report['quality']['recall_at_4'], 'MRR@4:', report['quality']['mrr_at_4'])
    if not report['passed']:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
