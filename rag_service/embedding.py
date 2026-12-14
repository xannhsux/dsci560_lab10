import numpy as np
from fastembed import TextEmbedding

class Encoder:
    """The same local model is used for document and query representations."""
    def __init__(self, settings):
        self.name = settings.model
        self.model = TextEmbedding(model_name=self.name, cache_dir=settings.cache_dir,
                                   threads=settings.threads)
        self.dimension = TextEmbedding.get_embedding_size(self.name)

    @staticmethod
    def normalize(vectors):
        vectors = np.ascontiguousarray(vectors, dtype='float32')
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    def documents(self, texts):
        return self.normalize(list(self.model.passage_embed(texts, batch_size=32)))

    def queries(self, texts):
        return self.normalize(list(self.model.query_embed(texts, batch_size=32)))
