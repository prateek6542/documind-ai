
from app.services.indexing import DocumentIndexingService
from app.services.search import SemanticSearchService
from app.services.answer_generation import AnswerGenerationService
from app.services.vector_store import VectorStore


TEST_OWNER_ID = "test-owner-123"


def test_real_rag_question_answering(tmp_path):

    # Step 1: Create a sample company report.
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

    # Step 2: Create an isolated ChromaDB database.
    vector_store = VectorStore(
        database_path=str(tmp_path / "rag_chroma"),
        collection_name="rag_integration",
    )

    # Step 3: Initialize services.
    indexing_service = DocumentIndexingService(
        vector_store=vector_store
    )

    search_service = SemanticSearchService(
        vector_store=vector_store
    )

    answer_service = AnswerGenerationService(
        search_service=search_service
    )

    # Step 4: Index the document with its owner ID.
    indexing_result = indexing_service.index_document(
        file_path=str(document_path),
        owner_id=TEST_OWNER_ID,
    )

    assert indexing_result["status"] == "indexed"
    assert indexing_result["owner_id"] == TEST_OWNER_ID
    assert indexing_result["stored_chunks"] > 0

    # Step 5: Ask a question whose answer exists.
    result = answer_service.generate_answer(
        question="How much revenue did the company generate in 2025?",
        owner_id=TEST_OWNER_ID,
        top_k=3,
    )

    # Step 6: Verify answer generation.
    print("\nGenerated Answer:")
    print(result["answer"])

    print("\nRetrieved Sources:")
    for source in result["sources"]:
        print(source)

    assert result["status"] == "success"
    assert len(result["answer"]) > 0

    # Verify source attribution.
    assert len(result["sources"]) > 0

    assert any(
        source["filename"] == "company_report.txt"
        for source in result["sources"]
    )

    assert "[Source " in result["answer"]


def test_rag_handles_missing_information(tmp_path):

    # Step 1: Create a document without profit information.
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

    # Step 2: Create an isolated ChromaDB database.
    vector_store = VectorStore(
        database_path=str(tmp_path / "missing_chroma"),
        collection_name="missing_information_test",
    )

    # Step 3: Initialize services.
    indexing_service = DocumentIndexingService(
        vector_store=vector_store
    )

    search_service = SemanticSearchService(
        vector_store=vector_store
    )

    answer_service = AnswerGenerationService(
        search_service=search_service
    )

    # Step 4: Index the document with its owner ID.
    indexing_result = indexing_service.index_document(
        file_path=str(document_path),
        owner_id=TEST_OWNER_ID,
    )

    assert indexing_result["status"] == "indexed"
    assert indexing_result["owner_id"] == TEST_OWNER_ID

    # Step 5: Ask a question whose answer is missing.
    result = answer_service.generate_answer(
        question="What was the company's net profit in 2025?",
        owner_id=TEST_OWNER_ID,
        top_k=3,
    )

    print("\nMissing Information Test:")
    print("Status:", result["status"])
    print("Answer:", result["answer"])

    # Step 6: Verify safe handling of missing information.
    assert result["status"] == "insufficient_context"

    assert len(result["sources"]) > 0

    assert answer_service.is_insufficient_context(
        result["answer"]
    )
