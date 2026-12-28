
from unittest.mock import Mock

import pytest

from app.services.answer_generation import AnswerGenerationService


TEST_OWNER_ID = "test-owner-123"


@pytest.fixture
def mock_search_service():
    return Mock()


@pytest.fixture
def mock_language_model():
    return Mock()


@pytest.fixture
def answer_service(mock_search_service, mock_language_model):
    return AnswerGenerationService(
        search_service=mock_search_service,
        language_model=mock_language_model,
    )


def sample_chunks():
    return [
        {
            "chunk_id": "doc_123_0",
            "text": "The company generated 50 million rupees in revenue.",
            "metadata": {
                "filename": "report.pdf",
                "page_number": 2,
            },
            "similarity_score": 0.95,
        }
    ]


def test_build_prompt_contains_question_and_context(answer_service):
    prompt = answer_service.build_prompt(
        question="What was the revenue?",
        retrieved_chunks=sample_chunks(),
    )

    assert "What was the revenue?" in prompt
    assert "50 million rupees" in prompt
    assert "report.pdf" in prompt
    assert "Page: 2" in prompt
    assert "Do not use outside knowledge" in prompt
    assert "[Source 1]" in prompt


def test_generate_answer_success(
    answer_service,
    mock_search_service,
    mock_language_model,
):
    mock_search_service.search_documents.return_value = (
        sample_chunks()
    )

    mock_language_model.generate_response.return_value = (
        "The company's revenue was 50 million rupees. [Source 1]"
    )

    result = answer_service.generate_answer(
        question="What was the company's revenue?",
        owner_id=TEST_OWNER_ID,
    )

    assert result["status"] == "success"
    assert "50 million rupees" in result["answer"]
    assert len(result["sources"]) == 1
    assert result["sources"][0]["filename"] == "report.pdf"
    assert result["sources"][0]["page_number"] == 2

    mock_search_service.search_documents.assert_called_once_with(
        query="What was the company's revenue?",
        owner_id=TEST_OWNER_ID,
        top_k=3,
    )

    mock_language_model.generate_response.assert_called_once()


def test_no_context_does_not_call_llm(
    answer_service,
    mock_search_service,
    mock_language_model,
):
    mock_search_service.search_documents.return_value = []

    result = answer_service.generate_answer(
        question="What was the revenue?",
        owner_id=TEST_OWNER_ID,
    )

    assert result["status"] == "no_context"
    assert result["sources"] == []

    mock_language_model.generate_response.assert_not_called()


def test_empty_question_raises_error(answer_service):
    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):
        answer_service.generate_answer(
            question="   ",
            owner_id=TEST_OWNER_ID,
        )


def test_invalid_question_type_raises_error(answer_service):
    with pytest.raises(
        TypeError,
        match="Question must be a string",
    ):
        answer_service.generate_answer(
            question=123,
            owner_id=TEST_OWNER_ID,
        )


def test_llm_receives_low_temperature(
    answer_service,
    mock_search_service,
    mock_language_model,
):
    mock_search_service.search_documents.return_value = (
        sample_chunks()
    )

    mock_language_model.generate_response.return_value = (
        "Revenue was 50 million rupees."
    )

    answer_service.generate_answer(
        question="What was the revenue?",
        owner_id=TEST_OWNER_ID,
    )

    assert (
        mock_language_model.generate_response.call_args.kwargs[
            "temperature"
        ] == 0.1
    )


def test_valid_citations_are_accepted(answer_service):
    answer = (
        "Revenue was 50 million rupees. [Source 1]"
    )

    assert answer_service.validate_citations(
        answer,
        source_count=1,
    ) is True


def test_invalid_citation_is_rejected(answer_service):
    answer = (
        "Revenue was 50 million rupees. [Source 5]"
    )

    assert answer_service.validate_citations(
        answer,
        source_count=1,
    ) is False


def test_missing_citation_is_rejected(answer_service):
    answer = "Revenue was 50 million rupees."

    assert answer_service.validate_citations(
        answer,
        source_count=1,
    ) is False


def test_invalid_citation_returns_safe_response(
    answer_service,
    mock_search_service,
    mock_language_model,
):
    mock_search_service.search_documents.return_value = (
        sample_chunks()
    )

    mock_language_model.generate_response.return_value = (
        "The company's revenue was 50 million rupees. [Source 5]"
    )

    result = answer_service.generate_answer(
        question="What was the company's revenue?",
        owner_id=TEST_OWNER_ID,
    )

    assert result["status"] == "citation_validation_failed"
    assert result["sources"]
    assert "verifiable source citations" in result["answer"]


def test_document_id_is_forwarded_to_search(
    answer_service,
    mock_search_service,
):
    mock_search_service.search_documents.return_value = []

    answer_service.generate_answer(
        question="What was the revenue?",
        owner_id=TEST_OWNER_ID,
        document_id="doc-123",
    )

    mock_search_service.search_documents.assert_called_once_with(
        query="What was the revenue?",
        owner_id=TEST_OWNER_ID,
        top_k=3,
        document_id="doc-123",
    )


@pytest.mark.parametrize(
    "owner_id",
    [
        "",
        "   ",
        None,
        123,
    ],
)
def test_invalid_owner_id_raises_error(
    answer_service,
    owner_id,
):
    with pytest.raises(
        ValueError,
        match="valid document owner is required",
    ):
        answer_service.generate_answer(
            question="What was the revenue?",
            owner_id=owner_id,
        )
