
from uuid import uuid4

import pytest

from app.services.indexing import DocumentIndexingService
from app.services.search import SemanticSearchService
from app.services.answer_generation import AnswerGenerationService
from app.services.vector_store import VectorStore


TEST_OWNER_ID = "test-owner-123"


@pytest.fixture
def vector_store():
    collection_name = f"rag_test_{uuid4().hex}"

    store = VectorStore(
        host="127.0.0.1",
        port=8001,
        collection_name=collection_name,
    )

    yield store

    store.client.delete_collection(collection_name)


def test_real_rag_question_answering(tmp_path, vector_store):
    document_path = tmp_path / "company_report.txt"

    document_path.write_text(
        """
        Company Financial Report 2025

        Revenue:
        The company generated 50 million rupees
        in revenue during the financial year 2025.

        Profit:
        The company recorded a net profit of
        12 million rupees during the financial year 2025.

        Customer Growth:
        The company acquired 15000 new customers
        during the financial year 2025.

        Technology:
        The company uses artificial intelligence
        to automate business operations.
        """,
        encoding="utf-8",
    )

    indexing_service = DocumentIndexingService(
        vector_store=vector_store
    )

    search_service = SemanticSearchService(
        vector_store=vector_store
    )

    answer_service = AnswerGenerationService(
        search_service=search_service
    )

    indexing_result = indexing_service.index_document(
        file_path=str(document_path),
        owner_id=TEST_OWNER_ID,
    )

    assert indexing_result["status"] == "indexed"
    assert indexing_result["owner_id"] == TEST_OWNER_ID
    assert indexing_result["stored_chunks"] > 0

    result = answer_service.generate_answer(
        question="How much revenue did the company generate in 2025?",
        owner_id=TEST_OWNER_ID,
        top_k=3,
    )

    print("\nGenerated Answer:")
    print(result["answer"])

    print("\nRetrieved Sources:")
    for source in result["sources"]:
        print(source)

    assert result["status"] == "success"
    assert len(result["answer"]) > 0

    assert len(result["sources"]) > 0

    assert any(
        source["filename"] == "company_report.txt"
        for source in result["sources"]
    )

    assert "[Source " in result["answer"]


def test_rag_handles_missing_information(tmp_path, vector_store):
    document_path = tmp_path / "limited_report.txt"

    document_path.write_text(
        """
        Company Report:

        The company generated 50 million rupees
        in revenue during 2025.

        The company acquired 15000 customers.
        """,
        encoding="utf-8",
    )

    indexing_service = DocumentIndexingService(
        vector_store=vector_store
    )

    search_service = SemanticSearchService(
        vector_store=vector_store
    )

    answer_service = AnswerGenerationService(
        search_service=search_service
    )

    indexing_result = indexing_service.index_document(
        file_path=str(document_path),
        owner_id=TEST_OWNER_ID,
    )

    assert indexing_result["status"] == "indexed"
    assert indexing_result["owner_id"] == TEST_OWNER_ID

    result = answer_service.generate_answer(
        question="What was the company's net profit in 2025?",
        owner_id=TEST_OWNER_ID,
        top_k=3,
    )

    print("\nMissing Information Test:")
    print("Status:", result["status"])
    print("Answer:", result["answer"])

    assert result["status"] == "insufficient_context"

    assert len(result["sources"]) > 0

    assert answer_service.is_insufficient_context(
        result["answer"]
    )
