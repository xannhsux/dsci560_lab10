"""End-to-end tests using real local embeddings, real Redis, and separate workers."""
import io
import json
import os
import shutil
import time

import httpx
import pytest

from benchmarks.rag_common import running_rag, wait_ready
from benchmarks.rag_cases import CASES
from rag_service.config import Settings
from rag_service.store import Store
from rag_service.worker import split_text, build_index

@pytest.fixture(scope='module')
def service():
    if not (os.getenv('REDIS_SERVER') or shutil.which('redis-server')):
        pytest.skip('Set REDIS_SERVER to run real Redis integration tests')
    with running_rag() as instance:
        yield instance

def test_chunks_preserve_boundaries_and_terminate():
    text = 'abcdefghijklmnopqrstuvwxyz' * 100
    chunks = split_text(text, size=100, overlap=20)
    assert chunks[0] == text[:100]
    assert chunks[-1].endswith(text[-20:])
    assert all(len(c) <= 100 for c in chunks)
    assert chunks[0][-20:] == chunks[1][:20]
    with pytest.raises(ValueError):
        split_text(text, size=10, overlap=10)

def test_auth_validation_and_optional_generation(service):
    client = service['client']
    response = httpx.post(service['base_url'] + '/search', json={'query': 'hello'}, trust_env=False)
    assert response.status_code == 401
    assert client.post('/documents', json={'text': '   '}).status_code == 422
    assert client.post('/documents/pdf', files={'file': ('bad.pdf', b'not a PDF')}).status_code == 422
    assert client.post('/search', json={'query': 'hello', 'k': 0}).status_code == 422
    assert client.post('/search', json={'query': 'hello'}).status_code == 503
    assert client.post('/answer', json={'query': 'hello'}).status_code == 503
    assert client.get('/jobs/not-a-job').status_code == 404

def test_real_semantic_retrieval_and_duplicate_delivery(service):
    client = service['client']
    ids = []
    for name, text, _ in CASES:
        response = client.post('/documents', json={'filename': name, 'text': text})
        assert response.status_code == 202
        ids.append(response.json()['job_id'])
    jobs = wait_ready(client, ids)
    assert all(job['chunks'] == '1' for job in jobs)
    before = service['redis'].hgetall(service['env']['RAG_NAMESPACE'] + ':snapshot')
    duplicate = client.post('/documents', json={'filename': CASES[0][0], 'text': CASES[0][1]})
    assert duplicate.json()['job_id'] == ids[0]
    # Force duplicate stream delivery; the document hash must still contain one entry per document.
    prefix = service['env']['RAG_NAMESPACE']
    service['redis'].xadd(prefix + ':ingest', {'job_id': ids[0]})
    time.sleep(0.5)
    assert service['redis'].hlen(prefix + ':documents') == len(CASES)
    assert client.get('/jobs/' + ids[0]).json()['state'] == 'ready'
    after = service['redis'].hgetall(prefix + ':snapshot')
    assert before[b'version'] == after[b'version']
    for filename, _, question in CASES:
        response = client.post('/search', json={'query': question, 'k': 4})
        assert response.status_code == 200, response.text
        hits = response.json()['hits']
        assert filename in [h['filename'] for h in hits], (question, hits)
        assert len(hits) == 4
        assert all(h['text'] and h['document_id'] and h['chunk_id'] == 0 for h in hits)

def test_failed_pdf_job_is_reported(service):
    client = service['client']
    response = client.post('/documents/pdf', files={'file': ('broken.pdf', b'%PDF-1.4\nmalformed')})
    assert response.status_code == 202
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        job = client.get('/jobs/' + response.json()['job_id']).json()
        if job['state'] == 'failed':
            break
        time.sleep(0.1)
    assert job['state'] == 'failed'
    assert int(job['attempts']) == 3

def test_pending_work_is_recovered_after_consumer_crash(service):
    # Create an isolated queue namespace and simulate a crash after XREADGROUP, before ACK.
    settings = Settings(redis_url=service['env']['RAG_REDIS_URL'],
                        prefix=service['env']['RAG_NAMESPACE'] + ':recovery', reclaim_ms=1)
    store = Store(settings)
    job_id = store.enqueue(b'Recovery test text', 'recovery.txt', 'text')
    store.ensure_group('ingest', 'ingest')
    first = store.r.xreadgroup('ingest', 'dead-consumer', {store.k('ingest'): '>'}, count=1)
    time.sleep(0.01)
    claimed = store.next_message('ingest', 'replacement-consumer')
    assert claimed[0] == first[0][1][0][0]
    assert claimed[1][b'job_id'].decode() == job_id

def test_valid_pdf_is_indexed_with_source_metadata(service):
    from pypdf import PdfWriter
    from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'),
                             NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(b'BT /F1 12 Tf 10 200 Td (Astronomy observatory telescope mirror calibration protocol.) Tj ET')
    page[NameObject('/Contents')] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    client = service['client']
    response = client.post('/documents/pdf', files={'file': ('observatory.pdf', output.getvalue())})
    assert response.status_code == 202
    wait_ready(client, [response.json()['job_id']])
    result = client.post('/search', json={'query': 'How is the telescope mirror calibrated?', 'k': 1}).json()
    assert result['hits'][0]['filename'] == 'observatory.pdf'
    assert 'calibration' in result['hits'][0]['text']

def test_stale_index_snapshot_cannot_overwrite_new_data(service, monkeypatch):
    import numpy as np
    settings = Settings(redis_url=service['env']['RAG_REDIS_URL'],
                        prefix=service['env']['RAG_NAMESPACE'] + ':snapshot-test')
    store = Store(settings)
    job_id = store.enqueue(b'text', 'snapshot.txt', 'text')
    store.ensure_group('ingest', 'ingest')
    message = store.next_message('ingest', 'test')
    store.commit_document(job_id, [{'document_id': job_id, 'filename': 'snapshot.txt', 'chunk_id': 0, 'text': 'text'}],
                          np.array([[1, 0, 0]], dtype='float32'), 'test', message[0])
    original = store.r.eval
    changed = False
    def race(script, *args):
        nonlocal changed
        if "'snapshot'" not in script and "for i=6,#ARGV" in script and not changed:
            store.r.incr(store.k('revision'))
            changed = True
        return original(script, *args)
    monkeypatch.setattr(store.r, 'eval', race)
    assert build_index(store) is False
    assert not store.r.exists(store.k('snapshot'))
    assert build_index(store) is True
    assert store.job(job_id)['state'] == 'ready'

def test_namespace_rejects_mixed_embedding_models(service):
    with pytest.raises(ValueError, match='different embedding model'):
        Store(Settings(redis_url=service['env']['RAG_REDIS_URL'],
                       prefix=service['env']['RAG_NAMESPACE'], model='sentence-transformers/all-MiniLM-L6-v2'))

def test_query_embedding_cache_is_bounded_and_reuses_embeddings():
    import faiss
    import numpy as np
    from rag_service.search import SearchEngine
    index = faiss.IndexFlatIP(3)
    index.add(np.array([[1, 0, 0]], dtype='float32'))
    class FakeRedis:
        def hget(self, *args):
            return b'1'
        def hmget(self, *args):
            return [b'1', faiss.serialize_index(index).tobytes(),
                    json.dumps([{'document_id': 'doc', 'filename': 'doc.txt', 'chunk_id': 0, 'text': 'source'}]).encode(), b'test']
    class FakeEncoder:
        name = 'test'
        calls = 0
        def queries(self, texts):
            self.calls += len(texts)
            return np.array([[1, 0, 0]] * len(texts), dtype='float32')
    class FakeStore:
        settings = Settings(query_cache_size=1)
        r = FakeRedis()
        def k(self, key):
            return key
    encoder = FakeEncoder()
    engine = SearchEngine(FakeStore(), encoder)
    assert not engine.search_many([('first', 1)])[0]['embedding_cache_hit']
    assert engine.search_many([('first', 1)])[0]['embedding_cache_hit']
    assert encoder.calls == 1
    engine.search_many([('second', 1)])
    assert len(engine.query_cache) == 1
    assert not engine.search_many([('first', 1)])[0]['embedding_cache_hit']
    assert encoder.calls == 3
