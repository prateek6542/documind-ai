
import gc
from uuid import uuid4

import pytest

from app.services.vector_store import VectorStore


TEST_OWNER_ID = "test-owner-123"
OTHER_OWNER_ID = "other-owner-456"

CHROMA_HOST = "127.0.0.1"
CHROMA_PORT = 8001


@pytest.fixture
def vector_store():
    """
    Create an isolated collection on the centralized ChromaDB server.

    Each test receives a unique collection to prevent interference
    with other tests or application data.
    """

    collection_name = f"test_documents_{uuid4().hex}"

    store = VectorStore(
        host=CHROMA_HOST,
        port=CHROMA_PORT,
        collection_name=collection_name,
    )

    yield store

    # Remove the test collection after each test.
    store.client.delete_collection(collection_name)
    gc.collect()


def sample_chunks():
    return [
        {
            "document_id": "doc_123",
            "owner_id": TEST_OWNER_ID,
            "filename": "report.pdf",
            "file_type": "pdf",
            "chunk_index": 0,
            "page_number": 1,
            "text": "Revenue increased by 25 percent.",
            "embedding": [1.0, 0.0, 0.0],
        },
        {
            "document_id": "doc_123",
            "owner_id": TEST_OWNER_ID,
            "filename": "report.pdf",
            "file_type": "pdf",
            "chunk_index": 1,
            "page_number": 2,
            "text": "Expenses decreased by 10 percent.",
            "embedding": [0.8, 0.6, 0.0],
        },
        {
            "document_id": "doc_456",
            "owner_id": TEST_OWNER_ID,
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

    stored = vector_store.collection.get(
        ids=["doc_123_0"],
        include=["metadatas"],
    )

    assert stored["metadatas"][0]["owner_id"] == TEST_OWNER_ID


def test_search_returns_relevant_chunks(vector_store):
    vector_store.add_chunks(sample_chunks())

    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        owner_id=TEST_OWNER_ID,
        top_k=2,
    )

    assert len(results) == 2

    assert results[0]["chunk_id"] == "doc_123_0"
    assert results[0]["text"] == "Revenue increased by 25 percent."

    assert results[0]["similarity_score"] == pytest.approx(1.0)

    assert results[0]["metadata"]["filename"] == "report.pdf"
    assert results[0]["metadata"]["page_number"] == 1
    assert results[0]["metadata"]["owner_id"] == TEST_OWNER_ID


def test_search_respects_top_k(vector_store):
    vector_store.add_chunks(sample_chunks())

    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        owner_id=TEST_OWNER_ID,
        top_k=1,
    )

    assert len(results) == 1


def test_search_filters_by_document_id(vector_store):
    vector_store.add_chunks(sample_chunks())

    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        owner_id=TEST_OWNER_ID,
        document_id="doc_123",
        top_k=3,
    )

    assert len(results) == 2

    assert all(
        result["metadata"]["document_id"] == "doc_123"
        for result in results
    )

    assert all(
        result["metadata"]["owner_id"] == TEST_OWNER_ID
        for result in results
    )


def test_delete_document(vector_store):
    vector_store.add_chunks(sample_chunks())

    vector_store.delete_document("doc_123")

    assert vector_store.count() == 1

    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        owner_id=TEST_OWNER_ID,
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
        query_embedding=[1.0, 0.0, 0.0],
        owner_id=TEST_OWNER_ID,
    )

    assert results == []


def test_missing_embedding(vector_store):
    chunks = [
        {
            "document_id": "doc_123",
            "owner_id": TEST_OWNER_ID,
            "filename": "report.pdf",
            "file_type": "pdf",
            "chunk_index": 0,
            "text": "Sample content.",
        }
    ]

    with pytest.raises(ValueError, match="embedding"):
        vector_store.add_chunks(chunks)


def test_missing_owner_id(vector_store):
    chunks = [
        {
            "document_id": "doc_123",
            "filename": "report.pdf",
            "file_type": "pdf",
            "chunk_index": 0,
            "text": "Sample content.",
            "embedding": [1.0, 0.0, 0.0],
        }
    ]

    with pytest.raises(ValueError, match="owner_id"):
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
        owner_id=TEST_OWNER_ID,
        top_k=1,
    )

    assert results[0]["text"] == "Updated revenue information."


def test_persistence_after_reinitialization(vector_store):
    """
    Verify that stored data remains accessible through a new
    HTTP client connected to the same ChromaDB collection.
    """

    vector_store.add_chunks(sample_chunks())

    assert vector_store.count() == 3

    collection_name = vector_store.collection.name

    new_store = VectorStore(
        host=CHROMA_HOST,
        port=CHROMA_PORT,
        collection_name=collection_name,
    )

    assert new_store.count() == 3

    results = new_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        owner_id=TEST_OWNER_ID,
        top_k=1,
    )

    assert results[0]["chunk_id"] == "doc_123_0"


# --------------------------------------------------
# Multi-user ownership isolation tests
# --------------------------------------------------

def test_user_cannot_search_another_users_chunks(vector_store):
    user_a_chunks = sample_chunks()

    user_b_chunks = [
        {
            "document_id": "doc_789",
            "owner_id": OTHER_OWNER_ID,
            "filename": "private_report.pdf",
            "file_type": "pdf",
            "chunk_index": 0,
            "page_number": 1,
            "text": "Private financial information.",
            "embedding": [1.0, 0.0, 0.0],
        }
    ]

    vector_store.add_chunks(user_a_chunks)
    vector_store.add_chunks(user_b_chunks)

    user_a_results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        owner_id=TEST_OWNER_ID,
        top_k=10,
    )

    user_b_results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        owner_id=OTHER_OWNER_ID,
        top_k=10,
    )

    assert len(user_a_results) == 3
    assert len(user_b_results) == 1

    assert all(
        result["metadata"]["owner_id"] == TEST_OWNER_ID
        for result in user_a_results
    )

    assert all(
        result["metadata"]["owner_id"] == OTHER_OWNER_ID
        for result in user_b_results
    )

    assert all(
        result["metadata"]["document_id"] != "doc_789"
        for result in user_a_results
    )


def test_user_cannot_search_another_users_document_by_id(
    vector_store,
):
    vector_store.add_chunks(sample_chunks())

    results = vector_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        owner_id=OTHER_OWNER_ID,
        document_id="doc_123",
        top_k=10,
    )

    assert results == []


# --------------------------------------------------
# Ownership validation tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "owner_id",
    [
        "",
        "   ",
        None,
        123,
    ],
)
def test_search_rejects_invalid_owner_id(
    vector_store,
    owner_id,
):
    with pytest.raises(ValueError, match="owner"):
        vector_store.search(
            query_embedding=[1.0, 0.0, 0.0],
            owner_id=owner_id,
        )
