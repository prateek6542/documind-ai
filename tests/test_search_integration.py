
from uuid import uuid4

import pytest

from app.services.indexing import DocumentIndexingService
from app.services.search import SemanticSearchService
from app.services.vector_store import VectorStore


TEST_OWNER_ID = "test-owner-123"


@pytest.fixture
def vector_store():
    collection_name = f"search_test_{uuid4().hex}"

    store = VectorStore(
        host="127.0.0.1",
        port=8001,
        collection_name=collection_name,
    )

    yield store

    store.client.delete_collection(collection_name)


def test_real_semantic_search(tmp_path, vector_store):
    document_path = tmp_path / "company_report.txt"

    document_path.write_text(
        """
        Company Financial Report

        Revenue Performance:
        The company generated revenue of 50 million rupees
        during the financial year 2025.

        Profit Performance:
        The company recorded a net profit of 12 million rupees
        during the financial year 2025.

        Technology:
        The company uses artificial intelligence and machine
        learning to improve business operations.

        Customer Growth:
        The company acquired 15000 new customers during 2025.
        """,
        encoding="utf-8",
    )

    indexing_service = DocumentIndexingService(
        vector_store=vector_store
    )

    search_service = SemanticSearchService(
        vector_store=vector_store
    )

    indexing_result = indexing_service.index_document(
        file_path=str(document_path),
        owner_id=TEST_OWNER_ID,
    )

    assert indexing_result["status"] == "indexed"
    assert indexing_result["owner_id"] == TEST_OWNER_ID
    assert indexing_result["stored_chunks"] > 0

    results = search_service.search_documents(
        query="How much money did the company earn in revenue?",
        owner_id=TEST_OWNER_ID,
        top_k=3,
    )

    assert len(results) > 0

    assert any(
        "50 million rupees" in result["text"]
        for result in results
    )

    best_result = results[0]

    assert best_result["metadata"]["filename"] == (
        "company_report.txt"
    )

    assert best_result["metadata"]["document_id"] == (
        indexing_result["document_id"]
    )

    assert best_result["metadata"]["owner_id"] == TEST_OWNER_ID
    assert isinstance(best_result["similarity_score"], float)


def test_search_different_topics(tmp_path, vector_store):
    document_path = tmp_path / "business_report.txt"

    document_path.write_text(
        """
        Finance:
        The company earned 50 million rupees in revenue.

        Technology:
        The company uses artificial intelligence
        for business automation.

        Customers:
        The company acquired 15000 new customers.
        """,
        encoding="utf-8",
    )

    indexing_service = DocumentIndexingService(
        vector_store=vector_store
    )

    search_service = SemanticSearchService(
        vector_store=vector_store
    )

    indexing_result = indexing_service.index_document(
        file_path=str(document_path),
        owner_id=TEST_OWNER_ID,
    )

    assert indexing_result["status"] == "indexed"

    results = search_service.search_documents(
        query="Which technology is used for automation?",
        owner_id=TEST_OWNER_ID,
        top_k=1,
    )

    assert len(results) == 1

    assert "artificial intelligence" in (
        results[0]["text"].lower()
    )

    assert results[0]["similarity_score"] > 0

    assert results[0]["metadata"]["owner_id"] == TEST_OWNER_ID
