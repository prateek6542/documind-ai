
import numpy as np


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:
    """
    Calculate cosine similarity between two vectors.
    """

    if not isinstance(vector_a, (list, tuple, np.ndarray)):
        raise TypeError("First vector must be a list or array.")

    if not isinstance(vector_b, (list, tuple, np.ndarray)):
        raise TypeError("Second vector must be a list or array.")

    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Vectors must be one-dimensional.")

    if a.size == 0 or b.size == 0:
        raise ValueError("Vectors cannot be empty.")

    if a.shape != b.shape:
        raise ValueError("Vectors must have the same dimensions.")

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Vectors must contain finite numbers.")

    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Zero vectors cannot be compared.")

    similarity = np.dot(a, b) / (magnitude_a * magnitude_b)

    return float(similarity)


def rank_chunks(
    query_embedding: list[float],
    chunks: list[dict],
    top_k: int = 3,
) -> list[dict]:
    """
    Rank document chunks by their similarity to a query.
    """

    if not isinstance(chunks, list):
        raise TypeError("Chunks must be a list.")

    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError("top_k must be an integer.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if not chunks:
        return []

    ranked_chunks = []

    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise TypeError("Every chunk must be a dictionary.")

        if "embedding" not in chunk:
            raise ValueError("Every chunk must contain an embedding.")

        score = cosine_similarity(
            query_embedding,
            chunk["embedding"],
        )

        ranked_chunks.append({
            **chunk,
            "similarity_score": score,
        })

    ranked_chunks.sort(
        key=lambda item: item["similarity_score"],
        reverse=True,
    )

    return ranked_chunks[:top_k]
