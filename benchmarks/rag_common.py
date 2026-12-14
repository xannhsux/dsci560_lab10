"""Real Redis + API + independent worker processes for reproducible integration runs."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid

import httpx
import redis

ROOT = Path(__file__).resolve().parents[1]

def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]

@contextmanager
def running_rag(ingest_workers=2, start_workers=True, query_cache_size=0):
    executable = os.getenv('REDIS_SERVER') or shutil.which('redis-server')
    if not executable:
        raise RuntimeError('Install redis-server or set REDIS_SERVER to its executable')
    processes, logs = [], []
    with tempfile.TemporaryDirectory(prefix='semantic-rag-') as folder:
        redis_port, api_port = free_port(), free_port()
        env = os.environ.copy()
        env.update({'LC_ALL': 'C', 'LANG': 'C', 'RAG_REDIS_URL': f'redis://127.0.0.1:{redis_port}/0',
                    'RAG_NAMESPACE': 'test:' + uuid.uuid4().hex,
                    'RAG_QUERY_CACHE_SIZE': str(query_cache_size), 'RAG_RECLAIM_MS': '1000', 'RAG_API_KEY': 'local-test-key',
                    'RAG_LLM_MODEL': '', 'RAG_LLM_BASE_URL': '',
                    'RAG_MODEL_THREADS': '2', 'TOKENIZERS_PARALLELISM': 'false'})
        base_url = f'http://127.0.0.1:{api_port}'
        def launch(command, name):
            log = open(Path(folder) / (name + '.log'), 'w+')
            logs.append(log)
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            processes.append(process)
            return process
        try:
            launch([executable, '--bind', '127.0.0.1', '--port', str(redis_port),
                    '--save', '', '--appendonly', 'no', '--dir', folder], 'redis')
            connection = redis.Redis.from_url(env['RAG_REDIS_URL'])
            for _ in range(100):
                try:
                    if connection.ping():
                        break
                except redis.RedisError:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError('Test Redis did not start')
            api = launch([sys.executable, '-m', 'uvicorn', 'rag_service.api:app',
                          '--host', '127.0.0.1', '--port', str(api_port), '--no-access-log',
                          '--timeout-keep-alive', '120', '--backlog', '2048'], 'api')
            with httpx.Client(base_url=base_url, headers={'Authorization': 'Bearer local-test-key'},
                              timeout=120, trust_env=False) as client:
                for _ in range(1200):
                    if api.poll() is not None:
                        raise RuntimeError('Retrieval API failed to start')
                    try:
                        if client.get('/health', timeout=1).status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.1)
                else:
                    raise RuntimeError('Retrieval API startup timed out')
                workers = []
                if start_workers:
                    for i in range(ingest_workers):
                        workers.append(launch([sys.executable, '-m', 'rag_service.worker', 'ingest',
                                               '--consumer', f'ingest-{i}'], f'ingest-{i}'))
                    workers.append(launch([sys.executable, '-m', 'rag_service.worker', 'index',
                                           '--consumer', 'index-0'], 'index-0'))
                yield {'client': client, 'base_url': base_url, 'redis': connection,
                       'env': env, 'workers': workers, 'launch': launch, 'logs': logs}
        except BaseException:
            for log in logs:
                log.flush()
                log.seek(0)
                print(log.read()[-5000:])
            raise
        finally:
            for process in reversed(processes):
                process.terminate()
            for process in reversed(processes):
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            for log in logs:
                log.close()

def wait_ready(client, job_ids, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        jobs = [client.get('/jobs/' + job_id).json() for job_id in job_ids]
        if all(job.get('state') == 'ready' for job in jobs):
            return jobs
        failures = [job for job in jobs if job.get('state') == 'failed']
        if failures:
            raise AssertionError(f'Ingestion failed: {failures}')
        time.sleep(0.1)
    raise AssertionError(f'Jobs did not become ready: {jobs}')
