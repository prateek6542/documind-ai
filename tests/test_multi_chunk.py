
from uuid import uuid4

import pytest

from app.services.indexing import DocumentIndexingService
from app.services.search import SemanticSearchService
from app.services.vector_store import VectorStore


TEST_OWNER_ID = "test-owner-123"


@pytest.fixture
def vector_store():
    collection_name = f"multi_chunk_test_{uuid4().hex}"

    store = VectorStore(
        host="127.0.0.1",
        port=8001,
        collection_name=collection_name,
    )

    yield store

    store.client.delete_collection(collection_name)


def create_long_report(path):
    """
    Create a document with multiple distinct sections
    and enough content to generate several chunks.
    """

    filler = (
        "The organization maintains regular operational "
        "procedures and reviews its internal performance "
        "to improve business efficiency. "
    )

    sections = [
        (
            "Finance Department",
            "The company's annual revenue was 85 million "
            "rupees during the financial year 2025."
        ),
        (
            "Technology Department",
            "The company implemented artificial intelligence "
            "to automate customer support operations."
        ),
        (
            "Human Resources Department",
            "The company employed 420 full-time employees "
            "during the financial year 2025."
        ),
        (
            "Customer Department",
            "The organization acquired 25000 new customers "
            "during the financial year 2025."
        ),
    ]

    document_sections = []

    for title, fact in sections:
        section_text = (
            f"\n\n{title}\n\n"
            f"{fact}\n\n"
            + filler * 14
        )

        document_sections.append(section_text)

    path.write_text(
        "\n".join(document_sections),
        encoding="utf-8",
    )


def setup_services(tmp_path, vector_store):
    document_path = tmp_path / "large_company_report.txt"

    create_long_report(document_path)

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

    return (
        indexing_result,
        vector_store,
        search_service,
    )


def test_long_document_creates_multiple_chunks(
    tmp_path,
    vector_store,
):
    indexing_result, vector_store, _ = setup_services(
        tmp_path,
        vector_store,
    )

    print("\nIndexing result:")
    print(indexing_result)

    assert indexing_result["status"] == "indexed"
    assert indexing_result["owner_id"] == TEST_OWNER_ID
    assert indexing_result["total_chunks"] >= 4

    assert (
        indexing_result["stored_chunks"]
        == indexing_result["total_chunks"]
    )

    assert vector_store.count() >= 4


def test_retrieves_information_from_different_sections(
    tmp_path,
    vector_store,
):
    _, _, search_service = setup_services(
        tmp_path,
        vector_store,
    )

    questions = [
        (
            "What was the annual company revenue?",
            "85 million rupees",
        ),
        (
            "How did the company automate customer support?",
            "artificial intelligence",
        ),
        (
            "How many full-time employees did the company have?",
            "420 full-time employees",
        ),
        (
            "How many new customers were acquired?",
            "25000 new customers",
        ),
    ]

    for question, expected_text in questions:
        results = search_service.search_documents(
            query=question,
            owner_id=TEST_OWNER_ID,
            top_k=5,
        )

        print(f"\nQuestion: {question}")

        assert len(results) > 0

        for result in results:
            print({
                "chunk_index": result["metadata"]["chunk_index"],
                "similarity_score": result["similarity_score"],
            })

        assert any(
            expected_text.lower() in result["text"].lower()
            for result in results
        ), f"Expected information not retrieved: {expected_text}"


def test_multi_chunk_results_preserve_metadata(
    tmp_path,
    vector_store,
):
    indexing_result, _, search_service = setup_services(
        tmp_path,
        vector_store,
    )

    results = search_service.search_documents(
        query="Tell me about company employees",
        owner_id=TEST_OWNER_ID,
        top_k=3,
    )

    assert len(results) > 0

    for result in results:
        metadata = result["metadata"]

        assert metadata["filename"] == (
            "large_company_report.txt"
        )

        assert metadata["document_id"] == (
            indexing_result["document_id"]
        )

        assert metadata["owner_id"] == TEST_OWNER_ID
        assert isinstance(metadata["chunk_index"], int)
        assert isinstance(result["similarity_score"], float)


def test_top_k_limits_multi_chunk_results(
    tmp_path,
    vector_store,
):
    _, _, search_service = setup_services(
        tmp_path,
        vector_store,
    )

    results = search_service.search_documents(
        query="Tell me about company operations",
        owner_id=TEST_OWNER_ID,
        top_k=2,
    )

    assert len(results) <= 2
