
from unittest.mock import Mock, patch

import pytest

from app.services.search import SemanticSearchService


TEST_OWNER_ID = "test-owner-123"


@pytest.fixture
def mock_vector_store():
    return Mock()


@pytest.fixture
def search_service(mock_vector_store):
    return SemanticSearchService(
        vector_store=mock_vector_store
    )


def test_search_returns_relevant_results(
    search_service,
    mock_vector_store,
):
    mock_vector_store.count.return_value = 2

    expected_results = [
        {
            "chunk_id": "doc_123_0",
            "text": "Revenue increased by 25 percent.",
            "metadata": {
                "document_id": "doc_123",
                "owner_id": TEST_OWNER_ID,
                "filename": "report.pdf",
                "file_type": "pdf",
                "chunk_index": 0,
                "page_number": 1,
            },
            "similarity_score": 0.95,
        }
    ]

    mock_vector_store.search.return_value = expected_results

    with patch(
        "app.services.search.embedding_service.generate_embedding",
        return_value=[0.1, 0.2, 0.3],
    ) as mock_embedding:

        results = search_service.search_documents(
            "What was the revenue growth?",
            owner_id=TEST_OWNER_ID,
        )

    assert results == expected_results

    mock_embedding.assert_called_once_with(
        "What was the revenue growth?"
    )

    mock_vector_store.search.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        owner_id=TEST_OWNER_ID,
        top_k=50,
        document_id=None,
    )


def test_search_uses_larger_candidate_pool(
    search_service,
    mock_vector_store,
):
    mock_vector_store.count.return_value = 5
    mock_vector_store.search.return_value = []

    with patch(
        "app.services.search.embedding_service.generate_embedding",
        return_value=[0.1, 0.2, 0.3],
    ):

        search_service.search_documents(
            "Find revenue information",
            owner_id=TEST_OWNER_ID,
            top_k=5,
        )

    assert mock_vector_store.search.call_args.kwargs["top_k"] == 50
    assert (
        mock_vector_store.search.call_args.kwargs["owner_id"]
        == TEST_OWNER_ID
    )


def test_search_filters_by_document_id(
    search_service,
    mock_vector_store,
):
    mock_vector_store.count.return_value = 5
    mock_vector_store.search.return_value = []

    with patch(
        "app.services.search.embedding_service.generate_embedding",
        return_value=[0.1, 0.2, 0.3],
    ):

        search_service.search_documents(
            "Find revenue information",
            owner_id=TEST_OWNER_ID,
            document_id="doc_123",
        )

    mock_vector_store.search.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        owner_id=TEST_OWNER_ID,
        top_k=50,
        document_id="doc_123",
    )


def test_search_returns_empty_when_database_is_empty(
    search_service,
    mock_vector_store,
):
    mock_vector_store.count.return_value = 0

    with patch(
        "app.services.search.embedding_service.generate_embedding"
    ) as mock_embedding:

        results = search_service.search_documents(
            "Find revenue information",
            owner_id=TEST_OWNER_ID,
        )

    assert results == []

    mock_embedding.assert_not_called()
    mock_vector_store.search.assert_not_called()


def test_empty_query_raises_error(search_service):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        search_service.search_documents(
            "   ",
            owner_id=TEST_OWNER_ID,
        )


def test_invalid_query_type_raises_error(search_service):
    with pytest.raises(TypeError, match="Query must be a string"):
        search_service.search_documents(
            123,
            owner_id=TEST_OWNER_ID,
        )


def test_invalid_top_k_type_raises_error(search_service):
    with pytest.raises(TypeError, match="top_k must be an integer"):
        search_service.search_documents(
            "Find revenue",
            owner_id=TEST_OWNER_ID,
            top_k=2.5,
        )


def test_invalid_top_k_value_raises_error(search_service):
    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        search_service.search_documents(
            "Find revenue",
            owner_id=TEST_OWNER_ID,
            top_k=0,
        )


def test_boolean_top_k_raises_error(search_service):
    with pytest.raises(TypeError, match="top_k must be an integer"):
        search_service.search_documents(
            "Find revenue",
            owner_id=TEST_OWNER_ID,
            top_k=True,
        )


def test_low_similarity_unrelated_results_are_filtered(
    search_service,
    mock_vector_store,
):
    mock_vector_store.count.return_value = 2

    mock_vector_store.search.return_value = [
        {
            "chunk_id": "doc_1",
            "text": "Relevant information.",
            "metadata": {"filename": "report.pdf"},
            "similarity_score": 0.45,
        },
        {
            "chunk_id": "doc_2",
            "text": "Unrelated information.",
            "metadata": {"filename": "notes.txt"},
            "similarity_score": 0.15,
        },
    ]

    with patch(
        "app.services.search.embedding_service.generate_embedding",
        return_value=[0.1, 0.2, 0.3],
    ):
        results = search_service.search_documents(
            "Find relevant information.",
            owner_id=TEST_OWNER_ID,
        )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "doc_1"


def test_custom_similarity_threshold(mock_vector_store):
    service = SemanticSearchService(
        vector_store=mock_vector_store,
        min_similarity_score=0.40,
    )

    assert service.min_similarity_score == 0.40


def test_invalid_similarity_threshold_type(mock_vector_store):
    with pytest.raises(TypeError):
        SemanticSearchService(
            vector_store=mock_vector_store,
            min_similarity_score="0.25",
        )


def test_invalid_similarity_threshold_value(mock_vector_store):
    with pytest.raises(ValueError):
        SemanticSearchService(
            vector_store=mock_vector_store,
            min_similarity_score=1.5,
        )


def test_invalid_document_id_type(search_service):
    with pytest.raises(
        TypeError,
        match="Document ID must be a non-empty string",
    ):
        search_service.search_documents(
            "Find revenue",
            owner_id=TEST_OWNER_ID,
            document_id=123,
        )


def test_empty_document_id_raises_error(search_service):
    with pytest.raises(
        ValueError,
        match="Document ID must be a non-empty string",
    ):
        search_service.search_documents(
            "Find revenue",
            owner_id=TEST_OWNER_ID,
            document_id="   ",
        )


def test_keyword_match_can_recover_low_similarity_chunk(
    search_service,
    mock_vector_store,
):
    mock_vector_store.count.return_value = 5

    mock_vector_store.search.return_value = [
        {
            "chunk_id": "budget_chunk",
            "text": "The quarterly budget and expenditure were recorded.",
            "metadata": {"filename": "report.pdf"},
            "similarity_score": 0.279,
        },
        {
            "chunk_id": "visitor_chunk",
            "text": (
                "During the quarter, the library recorded "
                "4,800 visitor visits."
            ),
            "metadata": {"filename": "report.pdf"},
            "similarity_score": 0.199,
        },
    ]

    with patch(
        "app.services.search.embedding_service.generate_embedding",
        return_value=[0.1, 0.2, 0.3],
    ):
        results = search_service.search_documents(
            "What was the total number of visitor visits?",
            owner_id=TEST_OWNER_ID,
        )

    assert len(results) == 2
    assert results[0]["chunk_id"] == "visitor_chunk"
    assert results[1]["chunk_id"] == "budget_chunk"


def test_keyword_score_normalizes_plural_words():
    score = SemanticSearchService.calculate_keyword_score(
        "visitor visits",
        "The library recorded visitors visit.",
    )

    assert score == 1.0


def test_keyword_score_ignores_common_stop_words():
    score = SemanticSearchService.calculate_keyword_score(
        "What was the total number of visitor visits?",
        "The library recorded 4,800 visitor visits.",
    )

    assert score == 0.5


def test_search_limits_final_results_to_top_k(
    search_service,
    mock_vector_store,
):
    mock_vector_store.count.return_value = 5

    mock_vector_store.search.return_value = [
        {
            "chunk_id": "doc_1",
            "text": "Revenue growth increased significantly.",
            "metadata": {},
            "similarity_score": 0.90,
        },
        {
            "chunk_id": "doc_2",
            "text": "Revenue growth was positive.",
            "metadata": {},
            "similarity_score": 0.80,
        },
        {
            "chunk_id": "doc_3",
            "text": "Revenue growth improved.",
            "metadata": {},
            "similarity_score": 0.70,
        },
    ]

    with patch(
        "app.services.search.embedding_service.generate_embedding",
        return_value=[0.1, 0.2, 0.3],
    ):
        results = search_service.search_documents(
            "What was the revenue growth?",
            owner_id=TEST_OWNER_ID,
            top_k=2,
        )

    assert len(results) == 2
    assert results[0]["chunk_id"] == "doc_1"
    assert results[1]["chunk_id"] == "doc_2"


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
    search_service,
    owner_id,
):
    with pytest.raises(
        ValueError,
        match="owner",
    ):
        search_service.search_documents(
            "Find revenue information",
            owner_id=owner_id,
        )
