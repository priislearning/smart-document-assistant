
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def load_embedding_model():
    """
    Load the embedding model once and reuse it.
    """
    return SentenceTransformer(MODEL_NAME)


def generate_embeddings(chunks: list[dict]) -> np.ndarray:
    """
    Convert document chunks into numerical embeddings.
    """

    if not chunks:
        raise ValueError("Cannot generate embeddings for empty chunks.")

    texts = [chunk["text"] for chunk in chunks]

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return np.asarray(embeddings, dtype=np.float32)


def generate_query_embedding(query: str) -> np.ndarray:
    """
    Convert a user's question into an embedding.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    model = load_embedding_model()

    embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.asarray(embedding, dtype=np.float32)
