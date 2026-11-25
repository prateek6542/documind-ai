
import numpy as np
import pytest

from app.services.similarity import (
    cosine_similarity,
    rank_chunks,
)


def test_identical_vectors():
    vector = [1.0, 2.0, 3.0]

    result = cosine_similarity(vector, vector)

    assert result == pytest.approx(1.0)


def test_orthogonal_vectors():
    vector_a = [1.0, 0.0]
    vector_b = [0.0, 1.0]

    result = cosine_similarity(vector_a, vector_b)

    assert result == pytest.approx(0.0)


def test_opposite_vectors():
    vector_a = [1.0, 0.0]
    vector_b = [-1.0, 0.0]

    result = cosine_similarity(vector_a, vector_b)

    assert result == pytest.approx(-1.0)


def test_different_dimensions():
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])


def test_zero_vector():
    with pytest.raises(ValueError):
        cosine_similarity([0.0, 0.0], [1.0, 2.0])


def test_invalid_vector_values():
    with pytest.raises(ValueError):
        cosine_similarity([1.0, float("nan")], [1.0, 2.0])


def test_rank_chunks():
    query = [1.0, 0.0]

    chunks = [
        {
            "chunk_index": 0,
            "text": "Unrelated content",
            "embedding": [0.0, 1.0],
        },
        {
            "chunk_index": 1,
            "text": "Relevant content",
            "embedding": [0.9, 0.1],
        },
        {
            "chunk_index": 2,
            "text": "Very relevant content",
            "embedding": [1.0, 0.0],
        },
    ]

    result = rank_chunks(query, chunks, top_k=2)

    assert len(result) == 2
    assert result[0]["chunk_index"] == 2
    assert result[1]["chunk_index"] == 1


def test_empty_chunks():
    result = rank_chunks([1.0, 0.0], [])

    assert result == []


def test_invalid_top_k():
    with pytest.raises(ValueError):
        rank_chunks([1.0, 0.0], [], top_k=0)


def test_missing_embedding():
    chunks = [
        {
            "chunk_index": 0,
            "text": "Missing embedding",
        }
    ]

    with pytest.raises(ValueError):
        rank_chunks([1.0, 0.0], chunks)


def test_non_finite_embedding():
    with pytest.raises(ValueError):
        cosine_similarity(
            [1.0, 0.0],
            [float("inf"), 1.0],
        )
