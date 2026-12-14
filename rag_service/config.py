from dataclasses import dataclass, field
import os

@dataclass(frozen=True)
class Settings:
    redis_url: str = field(default_factory=lambda: os.getenv('RAG_REDIS_URL', 'redis://localhost:6379/0'))
    prefix: str = field(default_factory=lambda: os.getenv('RAG_NAMESPACE', 'rag:v1'))
    model: str = field(default_factory=lambda: os.getenv('RAG_EMBEDDING_MODEL', 'BAAI/bge-small-en-v1.5'))
    cache_dir: str = field(default_factory=lambda: os.getenv('FASTEMBED_CACHE_PATH', '.cache/fastembed'))
    threads: int = field(default_factory=lambda: int(os.getenv('RAG_MODEL_THREADS', '2')))
    max_bytes: int = 5 * 1024 * 1024
    max_characters: int = 500_000
    max_chunks: int = 1000
    chunk_size: int = 800
    chunk_overlap: int = 120
    query_cache_size: int = field(default_factory=lambda: int(os.getenv('RAG_QUERY_CACHE_SIZE', '512')))
    batch_size: int = 32
    queue_size: int = 1024
    reclaim_ms: int = field(default_factory=lambda: int(os.getenv('RAG_RECLAIM_MS', '60000')))

    def key(self, suffix):
        return f'{self.prefix}:{suffix}'
