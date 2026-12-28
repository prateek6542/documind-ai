
from app.services.indexing import DocumentIndexingService
from app.services.search import SemanticSearchService
from app.services.vector_store import VectorStore


TEST_OWNER_ID = "test-owner-123"


def test_real_semantic_search(tmp_path):

    # Step 1: Create a sample document.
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

    # Step 2: Create an isolated vector database.
    vector_store = VectorStore(
        database_path=str(tmp_path / "search_chroma"),
        collection_name="search_integration",
    )

    # Step 3: Create indexing and search services.
    indexing_service = DocumentIndexingService(
        vector_store=vector_store
    )

    search_service = SemanticSearchService(
        vector_store=vector_store
    )

    # Step 4: Index the document with its owner ID.
    indexing_result = indexing_service.index_document(
        file_path=str(document_path),
        owner_id=TEST_OWNER_ID,
    )

    assert indexing_result["status"] == "indexed"
    assert indexing_result["owner_id"] == TEST_OWNER_ID
    assert indexing_result["stored_chunks"] > 0

    # Step 5: Ask a natural-language question.
    results = search_service.search_documents(
        query="How much money did the company earn in revenue?",
        owner_id=TEST_OWNER_ID,
        top_k=3,
    )

    # Step 6: Verify that relevant information is retrieved.
    assert len(results) > 0

    assert any(
        "50 million rupees" in result["text"]
        for result in results
    )

    # Step 7: Verify document metadata.
    best_result = results[0]

    assert best_result["metadata"]["filename"] == (
        "company_report.txt"
    )

    assert best_result["metadata"]["document_id"] == (
        indexing_result["document_id"]
    )

    assert best_result["metadata"]["owner_id"] == TEST_OWNER_ID
    assert isinstance(best_result["similarity_score"], float)


def test_search_different_topics(tmp_path):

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

    vector_store = VectorStore(
        database_path=str(tmp_path / "topic_chroma"),
        collection_name="topic_integration",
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

    # Search for technology-related information.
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
