"""Redis is the shared job queue, document store, and atomic snapshot registry."""
import hashlib
import io
import json
import uuid

import numpy as np
import redis

# Job creation and queue insertion must be atomic, including duplicate submissions.
ENQUEUE = '''
if redis.call('EXISTS', KEYS[1]) == 1 then return 0 end
redis.call('HSET', KEYS[1], 'state', 'queued', 'filename', ARGV[1], 'kind', ARGV[2],
           'raw', ARGV[3], 'model', ARGV[4], 'attempts', 0)
redis.call('XADD', KEYS[2], '*', 'job_id', ARGV[5])
return 1
'''
# Immutable, content-addressed document IDs make duplicate delivery idempotent.
COMMIT_DOCUMENT = '''
if redis.call('HEXISTS', KEYS[1], ARGV[1]) == 0 then
 redis.call('HSET', KEYS[1], ARGV[1], ARGV[2])
 redis.call('INCR', KEYS[2])
 redis.call('HSET', KEYS[3], 'state', 'indexing', 'chunks', ARGV[3], 'worker', ARGV[4])
 redis.call('HDEL', KEYS[3], 'raw', 'error')
 redis.call('XADD', KEYS[4], '*', 'job_id', ARGV[1])
end
redis.call('XACK', KEYS[5], 'ingest', ARGV[5])
return 1
'''
# A revision check prevents publishing an index that misses a concurrent ingestion.
PUBLISH = '''
if redis.call('GET', KEYS[1]) ~= ARGV[1] then return 0 end
if redis.call('GET', KEYS[2]) ~= ARGV[2] then return 0 end
redis.call('HSET', KEYS[3], 'version', ARGV[2], 'index', ARGV[3], 'metadata', ARGV[4], 'model', ARGV[5])
for i=6,#ARGV do
 redis.call('HSET', ARGV[i], 'state', 'ready', 'index_version', ARGV[2])
end
return 1
'''
RELEASE = "if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end return 0"

class Store:
    def __init__(self, settings):
        self.settings = settings
        self.r = redis.Redis.from_url(settings.redis_url, socket_connect_timeout=5, socket_timeout=10)
        self.k = settings.key
        self.r.set(self.k('embedding-model'), settings.model, nx=True)
        if self.r.get(self.k('embedding-model')).decode() != settings.model:
            raise ValueError('Namespace already uses a different embedding model; select a new RAG_NAMESPACE')

    def enqueue(self, raw, filename, kind):
        job_id = hashlib.sha256(self.settings.model.encode() + kind.encode() + filename.encode() + raw).hexdigest()
        self.r.eval(ENQUEUE, 2, self.k('job:' + job_id), self.k('ingest'),
                    filename, kind, raw, self.settings.model, job_id)
        return job_id

    def job(self, job_id):
        data = self.r.hgetall(self.k('job:' + job_id))
        return {k.decode(): v.decode() for k, v in data.items() if k != b'raw'}

    def ensure_group(self, stream, group):
        try:
            self.r.xgroup_create(self.k(stream), group, id='0', mkstream=True)
        except redis.ResponseError as exc:
            if 'BUSYGROUP' not in str(exc):
                raise

    def next_message(self, stage, consumer):
        self.ensure_group(stage, stage)
        # Recover unacknowledged work from crashed workers before accepting fresh work.
        pending = self.r.xautoclaim(self.k(stage), stage, consumer,
                                   min_idle_time=self.settings.reclaim_ms, start_id='0-0', count=1)
        if pending[1]:
            return pending[1][0]
        rows = self.r.xreadgroup(stage, consumer, {self.k(stage): '>'}, count=1, block=1000)
        return rows[0][1][0] if rows else None

    def commit_document(self, job_id, metadata, vectors, consumer, message_id):
        output = io.BytesIO()
        np.savez_compressed(output, vectors=vectors,
                            metadata=np.array(json.dumps(metadata)), model=np.array(self.settings.model))
        self.r.eval(COMMIT_DOCUMENT, 5, self.k('documents'), self.k('revision'),
                    self.k('job:' + job_id), self.k('index'), self.k('ingest'),
                    job_id, output.getvalue(), len(metadata), consumer, message_id)

    def snapshot_documents(self):
        with self.r.pipeline(transaction=True) as pipe:
            pipe.hgetall(self.k('documents'))
            pipe.get(self.k('revision'))
            documents, revision = pipe.execute()
        return documents, revision

    def lock_index(self):
        token = uuid.uuid4().hex
        return token if self.r.set(self.k('index-lock'), token, nx=True, ex=60) else None

    def release_index(self, token):
        self.r.eval(RELEASE, 1, self.k('index-lock'), token)
