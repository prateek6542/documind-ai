
from app.services.indexing import DocumentIndexingService
from app.services.search import SemanticSearchService
from app.services.answer_generation import AnswerGenerationService
from app.services.vector_store import VectorStore


TEST_OWNER_ID = "test-owner-123"


def test_search_across_multiple_documents(tmp_path):

    # Create two independent documents.
    finance_path = tmp_path / "finance_report.txt"
    employee_path = tmp_path / "employee_report.txt"

    finance_path.write_text(
        """
        Financial Report 2025.

        The company generated 85 million rupees
        in annual revenue during 2025.

        The company recorded 15 million rupees
        in net profit during 2025.
        """,
        encoding="utf-8",
    )

    employee_path.write_text(
        """
        Human Resources Report 2025.

        The company employed 420 full-time employees
        during the financial year 2025.

        The company recruited 75 new employees
        during the same year.
        """,
        encoding="utf-8",
    )

    # Create one shared vector database.
    vector_store = VectorStore(
        database_path=str(tmp_path / "multi_document_chroma"),
        collection_name="multi_document_test",
    )

    # Initialize services.
    indexing_service = DocumentIndexingService(
        vector_store=vector_store
    )

    search_service = SemanticSearchService(
        vector_store=vector_store
    )

    answer_service = AnswerGenerationService(
        search_service=search_service
    )

    # Index both documents under the same owner.
    finance_result = indexing_service.index_document(
        file_path=str(finance_path),
        owner_id=TEST_OWNER_ID,
    )

    employee_result = indexing_service.index_document(
        file_path=str(employee_path),
        owner_id=TEST_OWNER_ID,
    )

    assert finance_result["status"] == "indexed"
    assert employee_result["status"] == "indexed"

    assert finance_result["owner_id"] == TEST_OWNER_ID
    assert employee_result["owner_id"] == TEST_OWNER_ID

    assert vector_store.count() == (
        finance_result["stored_chunks"]
        + employee_result["stored_chunks"]
    )

    # Search specifically for employee information.
    results = search_service.search_documents(
        query="How many full-time employees worked at the company?",
        owner_id=TEST_OWNER_ID,
        top_k=3,
    )

    assert len(results) > 0

    assert any(
        result["metadata"]["filename"] == "employee_report.txt"
        and "420 full-time employees" in result["text"]
        for result in results
    )

    # Generate a grounded answer.
    answer = answer_service.generate_answer(
        question="How many full-time employees did the company have in 2025?",
        owner_id=TEST_OWNER_ID,
        top_k=3,
    )

    print("\nGenerated Answer:")
    print(answer["answer"])

    print("\nSources:")
    for source in answer["sources"]:
        print(source)

    assert answer["status"] == "success"
    assert "420" in answer["answer"]

    assert any(
        source["filename"] == "employee_report.txt"
        for source in answer["sources"]
    )
