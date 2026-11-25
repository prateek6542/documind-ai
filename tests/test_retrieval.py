
import pytest

from app.services.retrieval import (
    embed_chunks,
    search_chunks,
)


def test_embed_chunks(monkeypatch):
    def fake_generate_embeddings(texts):
        return [
            [1.0, 0.0, 0.0]
            for _ in texts
        ]

    monkeypatch.setattr(
        "app.services.retrieval.embedding_service.generate_embeddings",
        fake_generate_embeddings,
    )

    chunks = [
        {
            "document_id": "doc_123",
            "filename": "report.pdf",
            "chunk_index": 0,
            "page_number": 1,
            "text": "Revenue increased by 25 percent.",
        },
        {
            "document_id": "doc_123",
            "filename": "report.pdf",
            "chunk_index": 1,
            "page_number": 2,
            "text": "Expenses decreased by 10 percent.",
        },
    ]

    result = embed_chunks(chunks)

    assert len(result) == 2
    assert len(result[0]["embedding"]) == 3
    assert result[0]["filename"] == "report.pdf"
    assert result[0]["page_number"] == 1


def test_embed_empty_chunks():
    result = embed_chunks([])

    assert result == []


def test_embed_chunks_invalid_input():
    with pytest.raises(TypeError):
        embed_chunks("not a list")


def test_embed_chunks_missing_text():
    chunks = [{"filename": "report.pdf"}]

    with pytest.raises(ValueError):
        embed_chunks(chunks)


def test_embed_chunks_empty_text():
    chunks = [{"text": "   "}]

    with pytest.raises(ValueError):
        embed_chunks(chunks)


def test_search_chunks(monkeypatch):
    def fake_generate_embedding(query):
        return [1.0, 0.0, 0.0]

    monkeypatch.setattr(
        "app.services.retrieval.embedding_service.generate_embedding",
        fake_generate_embedding,
    )

    embedded_chunks = [
        {
            "chunk_index": 0,
            "filename": "report.pdf",
            "page_number": 1,
            "text": "Unrelated information.",
            "embedding": [0.0, 1.0, 0.0],
        },
        {
            "chunk_index": 1,
            "filename": "report.pdf",
            "page_number": 2,
            "text": "Revenue increased by 25 percent.",
            "embedding": [0.9, 0.1, 0.0],
        },
        {
            "chunk_index": 2,
            "filename": "report.pdf",
            "page_number": 3,
            "text": "Revenue growth was strong.",
            "embedding": [1.0, 0.0, 0.0],
        },
    ]

    results = search_chunks(
        query="What was the revenue growth?",
        embedded_chunks=embedded_chunks,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["chunk_index"] == 2
    assert results[1]["chunk_index"] == 1

    assert "similarity_score" in results[0]
    assert results[0]["filename"] == "report.pdf"


def test_search_empty_chunks(monkeypatch):
    def fake_generate_embedding(query):
        return [1.0, 0.0, 0.0]

    monkeypatch.setattr(
        "app.services.retrieval.embedding_service.generate_embedding",
        fake_generate_embedding,
    )

    result = search_chunks("Revenue growth?", [])

    assert result == []


def test_search_empty_query():
    with pytest.raises(ValueError):
        search_chunks("", [])


def test_search_invalid_query():
    with pytest.raises(TypeError):
        search_chunks(None, [])


def test_search_invalid_top_k():
    with pytest.raises(ValueError):
        search_chunks("Revenue growth?", [], top_k=0)
