
import numpy as np
import pytest

from app.services.embedding import EmbeddingService


@pytest.fixture(scope="module")
def embedding_service():
    return EmbeddingService()


def test_single_embedding(embedding_service):
    text = "DocuMind AI is an intelligent document assistant."

    result = embedding_service.generate_embedding(text)

    assert isinstance(result, list)
    assert len(result) == 384
    assert all(isinstance(value, float) for value in result)


def test_multiple_embeddings(embedding_service):
    texts = [
        "Python is a programming language.",
        "Django is a Python web framework.",
        "The weather is sunny today.",
    ]

    results = embedding_service.generate_embeddings(texts)

    assert len(results) == 3
    assert all(len(vector) == 384 for vector in results)


def test_embedding_values_are_finite(embedding_service):
    result = embedding_service.generate_embedding(
        "Testing numerical embedding values."
    )

    assert np.isfinite(result).all()


def test_embedding_is_normalized(embedding_service):
    result = embedding_service.generate_embedding(
        "Testing normalized embeddings."
    )

    magnitude = np.linalg.norm(result)

    assert magnitude == pytest.approx(1.0, abs=1e-5)


def test_empty_text(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.generate_embedding("")


def test_non_string_input(embedding_service):
    with pytest.raises(TypeError):
        embedding_service.generate_embedding(None)


def test_empty_list(embedding_service):
    result = embedding_service.generate_embeddings([])

    assert result == []


def test_invalid_list_item(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.generate_embeddings([
            "Valid text",
            "",
        ])