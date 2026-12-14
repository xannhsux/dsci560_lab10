"""Microbatch real query embeddings; FAISS snapshots are immutable between reloads."""
import asyncio
from contextlib import suppress
from collections import OrderedDict
import json

import faiss
import numpy as np

class SearchEngine:
    def __init__(self, store, encoder):
        self.store, self.encoder = store, encoder
        self.version, self.index, self.metadata = None, None, []
        self.query_cache = OrderedDict()
        self.cache_size = max(0, store.settings.query_cache_size)

    def search_many(self, requests):
        faiss.omp_set_num_threads(1)
        # One atomic Redis command reads a consistent immutable snapshot.
        version = self.store.r.hget(self.store.k('snapshot'), 'version')
        if version is None:
            raise ValueError('No index is ready. Ingest a document and wait for ready status.')
        if version != self.version:
            version, blob, metadata, model = self.store.r.hmget(
                self.store.k('snapshot'), 'version', 'index', 'metadata', 'model')
            if model.decode() != self.encoder.name:
                raise ValueError('Snapshot model mismatch: select the correct RAG_NAMESPACE')
            self.index = faiss.deserialize_index(np.frombuffer(blob, dtype='uint8'))
            self.metadata = json.loads(metadata)
            self.version = version
        texts = [text for text, _ in requests]
        cache_hits = [text in self.query_cache for text in texts]
        resolved = {text: self.query_cache[text] for text in texts if text in self.query_cache}
        missing = list(dict.fromkeys(text for text in texts if text not in resolved))
        if missing:
            embedded = self.encoder.queries(missing)
            resolved.update(zip(missing, embedded))
        for text in texts:
            if self.cache_size:
                self.query_cache[text] = resolved[text]
                self.query_cache.move_to_end(text)
                while len(self.query_cache) > self.cache_size:
                    self.query_cache.popitem(last=False)
        vectors = np.ascontiguousarray([resolved[text] for text in texts], dtype='float32')
        max_k = min(max(k for _, k in requests), self.index.ntotal)
        scores, ids = self.index.search(vectors, max_k)
        results = []
        for row, (_, k) in enumerate(requests):
            hits = [{**self.metadata[int(idx)], 'score': float(score)}
                    for idx, score in zip(ids[row, :k], scores[row, :k]) if idx >= 0]
            results.append({'hits': hits, 'index_version': self.version.decode(),
                            'embedding_model': self.encoder.name, 'embedding_cache_hit': cache_hits[row]})
        return results

class Batcher:
    def __init__(self, engine, settings):
        self.engine, self.settings = engine, settings
        self.queue = asyncio.Queue(maxsize=settings.queue_size)
        self.task = None

    def start(self):
        self.task = asyncio.create_task(self.run())

    async def stop(self):
        self.task.cancel()
        with suppress(asyncio.CancelledError):
            await self.task
        while not self.queue.empty():
            _, future = self.queue.get_nowait()
            if not future.done():
                future.cancel()

    async def search(self, query, k):
        future = asyncio.get_running_loop().create_future()
        self.queue.put_nowait(((query, k), future))
        return await future

    async def run(self):
        while True:
            batch = [await self.queue.get()]
            await asyncio.sleep(0.005)
            while len(batch) < self.settings.batch_size and not self.queue.empty():
                batch.append(self.queue.get_nowait())
            try:
                results = await asyncio.to_thread(self.engine.search_many, [x for x, _ in batch])
                for (_, future), result in zip(batch, results):
                    if not future.done():
                        future.set_result(result)
            except Exception as exc:
                for _, future in batch:
                    if not future.done():
                        future.set_exception(exc)
