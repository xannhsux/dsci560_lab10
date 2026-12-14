"""Validate FAISS Top-4 ranking against a brute-force distance calculation.

This tests the search primitive, not PDF extraction, OpenAI embeddings, or LangChain.
"""
import faiss
import numpy as np


def test_faiss_top4_matches_brute_force():
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(1000, 384)).astype("float32")
    query = rng.normal(size=(1, 384)).astype("float32")
    index = faiss.IndexFlatL2(384)
    index.add(vectors)
    distances, neighbors = index.search(query, 4)
    expected_distances = ((vectors - query) ** 2).sum(axis=1)
    expected_indices = np.argsort(expected_distances)[:4]
    np.testing.assert_array_equal(neighbors[0], expected_indices)
    np.testing.assert_allclose(distances[0], expected_distances[expected_indices], rtol=1e-5)
