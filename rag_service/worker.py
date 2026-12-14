"""Run ingestion and indexing as independent processes, optionally on different hosts."""
import argparse
import io
import json
import logging
import os
import socket
import time
import uuid

import faiss
import numpy as np
from pypdf import PdfReader

from .config import Settings
from .embedding import Encoder
from .store import Store, PUBLISH

log = logging.getLogger(__name__)

def split_text(text, size=800, overlap=120):
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError('Require 0 <= overlap < chunk size')
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(' ', start + size // 2, end)
            if boundary > start:
                end = boundary
        part = text[start:end].strip()
        if part:
            chunks.append(part)
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks

def ingest(store, encoder, message_id, fields, consumer):
    job_id = fields[b'job_id'].decode()
    raw_job = store.r.hgetall(store.k('job:' + job_id))
    if not raw_job:
        raise ValueError('Missing job payload')
    if store.r.hexists(store.k('documents'), job_id):
        store.r.xack(store.k('ingest'), 'ingest', message_id)
        return
    if raw_job[b'model'].decode() != encoder.name:
        raise ValueError('Worker embedding model does not match job')
    store.r.hset(store.k('job:' + job_id), 'state', 'processing')
    raw = raw_job[b'raw']
    if raw_job[b'kind'] == b'pdf':
        text = '\n'.join(page.extract_text() or '' for page in PdfReader(io.BytesIO(raw)).pages)
    else:
        text = raw.decode('utf-8')
    if not text.strip():
        raise ValueError('Document contains no extractable text')
    if len(text) > store.settings.max_characters:
        raise ValueError('Extracted text exceeds document limit')
    chunks = split_text(text, store.settings.chunk_size, store.settings.chunk_overlap)
    if len(chunks) > store.settings.max_chunks:
        raise ValueError('Document exceeds chunk limit')
    vectors = encoder.documents(chunks)
    metadata = [{'document_id': job_id, 'filename': raw_job[b'filename'].decode(),
                 'chunk_id': i, 'text': chunk} for i, chunk in enumerate(chunks)]
    store.commit_document(job_id, metadata, vectors, consumer, message_id)

def build_index(store):
    token = store.lock_index()
    if token is None:
        return False
    try:
        documents, revision = store.snapshot_documents()
        if not documents:
            return True
        all_vectors, metadata, ids = [], [], []
        for job_id, payload in sorted(documents.items()):
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                if str(archive['model']) != store.settings.model:
                    raise ValueError('Mixed embedding models: use a different RAG_NAMESPACE')
                all_vectors.append(archive['vectors'])
                metadata.extend(json.loads(str(archive['metadata'])))
                ids.append(store.k('job:' + job_id.decode()))
        vectors = np.ascontiguousarray(np.concatenate(all_vectors), dtype='float32')
        faiss.omp_set_num_threads(1)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        published = store.r.eval(PUBLISH, 3, store.k('index-lock'), store.k('revision'),
                                 store.k('snapshot'), token, revision,
                                 faiss.serialize_index(index).tobytes(), json.dumps(metadata),
                                 store.settings.model, *ids)
        return bool(published)
    finally:
        store.release_index(token)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['ingest', 'index'])
    parser.add_argument('--consumer', default=f'{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    settings = Settings()
    store = Store(settings)
    encoder = Encoder(settings) if args.stage == 'ingest' else None
    while True:
        try:
            message = store.next_message(args.stage, args.consumer)
            if message is None:
                continue
            message_id, fields = message
            try:
                if args.stage == 'ingest':
                    ingest(store, encoder, message_id, fields, args.consumer)
                elif build_index(store):
                    store.r.xack(store.k('index'), 'index', message_id)
                else:
                    time.sleep(0.1)
            except Exception as exc:
                log.exception('Job failed')
                job_id = fields[b'job_id'].decode()
                key = store.k('job:' + job_id)
                attempts = store.r.hincrby(key, 'attempts', 1)
                # Do not regress a document already committed by a duplicate delivery.
                if not store.r.hexists(store.k('documents'), job_id) or args.stage == 'index':
                    store.r.hset(key, mapping={'error': str(exc), 'state': 'retrying' if attempts < 3 else 'failed'})
                if attempts >= 3:
                    store.r.xack(store.k(args.stage), args.stage, message_id)
                    store.r.xadd(store.k('dead-letter'), {'job_id': job_id, 'stage': args.stage, 'error': str(exc)})
        except KeyboardInterrupt:
            break
        except Exception:
            log.exception('Queue unavailable; retrying')
            time.sleep(1)

if __name__ == '__main__':
    main()
