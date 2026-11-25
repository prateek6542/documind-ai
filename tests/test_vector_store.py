
import gc

import pytest

from app.services.vector_store import VectorStore


@pytest.fixture
def vector_store(tmp_path):
    database_path = tmp_path / "test_chroma"

    return VectorStore(
        database_path=str(database_path),
        collection_name="test_documents",
    )


def sample_chunks():
    return [
        {
            "document_id": "doc_123",
            "filename": "report.pdf",
            "file_type": "pdf",
            "chunk_index": 0,
            "page_number": 1,
            "text": "Revenue increased by 25 percent.",
            "embedding": [1.0, 0.0, 0.0],
        },
        {
            "document_id": "doc_123",
            "filename": "report.pdf",
            "file_type": "pdf",
            "chunk_index": 1,
            "page_number": 2,
            "text": "Expenses decreased by 10 percent.",
            "embedding": [0.8, 0.6, 0.0],
        },
        {
            "document_id": "doc_456",
            "filename": "notes.txt",
            "file_type": "txt",
            "chunk_index": 0,
            "page_number": None,
            "text": "The weather is sunny today.",
            "embedding": [0.0, 1.0, 0.0],
        },
    ]


def test_initial_collection_is_empty(vector_store):
    assert vector_store.count() == 0


def test_add_chunks(vector_store):
    chunks = sample_chunks()

    result = vector_store.add_chunks(chunks)

    assert result == 3
    assert vector_store.count() == 3


def test_search_returns_relevant_chunks(vector_store):
    vector_store.add_chunks(sample_chunks())

    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=2,
    )

    assert len(results) == 2

    assert results[0]["chunk_id"] == "doc_123_0"
    assert results[0]["text"] == "Revenue increased by 25 percent."

    assert results[0]["similarity_score"] == pytest.approx(1.0)

    assert results[0]["metadata"]["filename"] == "report.pdf"
    assert results[0]["metadata"]["page_number"] == 1


def test_search_respects_top_k(vector_store):
    vector_store.add_chunks(sample_chunks())

    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=1,
    )

    assert len(results) == 1


def test_delete_document(vector_store):
    vector_store.add_chunks(sample_chunks())

    vector_store.delete_document("doc_123")

    assert vector_store.count() == 1

    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=3,
    )

    assert all(
        result["metadata"]["document_id"] != "doc_123"
        for result in results
    )


def test_empty_chunks(vector_store):
    result = vector_store.add_chunks([])

    assert result == 0
    assert vector_store.count() == 0


def test_search_empty_collection(vector_store):
    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0]
    )

    assert results == []


def test_missing_embedding(vector_store):
    chunks = [
        {
            "document_id": "doc_123",
            "filename": "report.pdf",
            "file_type": "pdf",
            "chunk_index": 0,
            "text": "Sample content.",
        }
    ]

    with pytest.raises(ValueError):
        vector_store.add_chunks(chunks)


def test_upsert_updates_existing_chunk(vector_store):
    chunks = sample_chunks()

    vector_store.add_chunks(chunks)

    updated_chunks = [
        {
            **chunks[0],
            "text": "Updated revenue information.",
        }
    ]

    result = vector_store.add_chunks(updated_chunks)

    assert result == 1
    assert vector_store.count() == 3

    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=1,
    )

    assert results[0]["text"] == "Updated revenue information."


def test_persistence_after_reinitialization(tmp_path):
    database_path = tmp_path / "persistent_chroma"

    store = VectorStore(
        database_path=str(database_path),
        collection_name="persistent_test",
    )

    store.add_chunks(sample_chunks())

    assert store.count() == 3

    # Close the first client reference.
    del store
    gc.collect()

    # Create a new client using the same database path.
    new_store = VectorStore(
        database_path=str(database_path),
        collection_name="persistent_test",
    )

    assert new_store.count() == 3

    results = new_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=1,
    )

    assert results[0]["chunk_id"] == "doc_123_0"
