
from uuid import uuid4

import pytest

from app.services.indexing import DocumentIndexingService
from app.services.search import SemanticSearchService
from app.services.vector_store import VectorStore


TEST_OWNER_ID = "test-owner-123"


@pytest.fixture
def vector_store():
    collection_name = f"retrieval_quality_{uuid4().hex}"

    store = VectorStore(
        host="127.0.0.1",
        port=8001,
        collection_name=collection_name,
    )

    yield store

    store.client.delete_collection(collection_name)


def test_retrieval_quality(tmp_path, vector_store):
    document_path = tmp_path / "company_report.txt"

    document_path.write_text(
        """
        Company Financial Report 2025.

        Revenue:
        The company generated 50 million rupees
        in revenue during the financial year 2025.

        Profit:
        The company recorded a net profit of
        12 million rupees during 2025.

        Technology:
        The company uses artificial intelligence
        and machine learning for business automation.

        Employees:
        The company employed 250 people in 2025.
        """,
        encoding="utf-8",
    )

    indexing_service = DocumentIndexingService(
        vector_store=vector_store
    )

    search_service = SemanticSearchService(
        vector_store=vector_store,
    )

    indexing_result = indexing_service.index_document(
        file_path=str(document_path),
        owner_id=TEST_OWNER_ID,
    )

    assert indexing_result["status"] == "indexed"
    assert indexing_result["owner_id"] == TEST_OWNER_ID
    assert indexing_result["stored_chunks"] > 0

    queries = [
        "How much revenue did the company generate?",
        "What was the company's net profit?",
        "Which technology does the company use?",
        "How many employees worked at the company?",
        "What is the CEO's home address?",
    ]

    for query in queries:
        results = search_service.search_documents(
            query=query,
            owner_id=TEST_OWNER_ID,
            top_k=3,
        )

        print(f"\nQuestion: {query}")

        if query == "What is the CEO's home address?":
            assert results == []

            print("Irrelevant results successfully rejected.")

            continue

        assert len(results) > 0

        for result in results:
            print({
                "text": result["text"],
                "similarity_score": result["similarity_score"],
            })

            assert (
                result["similarity_score"]
                >= search_service.min_similarity_score
            )

            assert isinstance(
                result["similarity_score"],
                float,
            )

            assert result["metadata"]["owner_id"] == TEST_OWNER_ID
