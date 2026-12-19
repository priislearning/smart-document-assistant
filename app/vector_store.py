
import faiss
import numpy as np


def build_faiss_index(embeddings: np.ndarray):
    """
    Build an exact cosine-similarity search index.

    Embeddings must already be normalized.
    """

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")

    if embeddings.shape[0] == 0:
        raise ValueError("Cannot build an index with no embeddings.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid numerical values.")

    vectors = np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )

    dimension = vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(vectors)

    return index


def search_chunks(
    index,
    query_embedding: np.ndarray,
    chunks: list[dict],
    top_k: int = 3,
    min_similarity: float = 0.2
) -> list[dict]:
    """
    Retrieve the top-K most similar document chunks.
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if index.ntotal != len(chunks):
        raise ValueError(
            "Index size and chunk count do not match."
        )

    query_vector = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    if query_vector.ndim == 1:
        query_vector = query_vector.reshape(1, -1)

    if query_vector.shape[1] != index.d:
        raise ValueError("Query embedding dimension mismatch.")

    if not np.isfinite(query_vector).all():
        raise ValueError("Query embedding contains invalid values.")

    if not np.isclose(np.linalg.norm(query_vector), 1.0, atol=1e-3):
        raise ValueError("Query embedding must be normalized.")

    query_vector = np.ascontiguousarray(query_vector)

    actual_k = min(top_k, index.ntotal)

    scores, indices = index.search(query_vector, actual_k)

    results = []

    for score, position in zip(scores[0], indices[0]):

        if position == -1:
            continue
        if score < min_similarity:
            continue
        chunk = chunks[int(position)]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "similarity_score": float(score)
        })

    return results
