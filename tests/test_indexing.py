
from unittest.mock import Mock, patch

import pytest

from app.services.indexing import DocumentIndexingService


TEST_OWNER_ID = "test-owner-123"


@pytest.fixture
def mock_vector_store():
    return Mock()


@pytest.fixture
def indexing_service(mock_vector_store):
    return DocumentIndexingService(
        vector_store=mock_vector_store
    )


@patch("app.services.indexing.embed_chunks")
@patch("app.services.indexing.create_document_chunks")
@patch("app.services.indexing.process_document")
def test_index_document_success(
    mock_process,
    mock_create_chunks,
    mock_embed,
    indexing_service,
    mock_vector_store,
):
    mock_process.return_value = {
        "filename": "report.pdf",
        "file_type": "pdf",
        "full_text": "Revenue increased this year.",
    }

    chunks = [
        {
            "document_id": "doc_123",
            "filename": "report.pdf",
            "file_type": "pdf",
            "chunk_index": 0,
            "page_number": 1,
            "text": "Revenue increased this year.",
        }
    ]

    owned_chunks = [
        {
            **chunks[0],
            "owner_id": TEST_OWNER_ID,
        }
    ]

    embedded_chunks = [
        {
            **owned_chunks[0],
            "embedding": [0.1, 0.2, 0.3],
        }
    ]

    mock_create_chunks.return_value = chunks
    mock_embed.return_value = embedded_chunks
    mock_vector_store.add_chunks.return_value = 1

    result = indexing_service.index_document(
        "report.pdf",
        owner_id=TEST_OWNER_ID,
    )

    assert result["document_id"] == "doc_123"
    assert result["owner_id"] == TEST_OWNER_ID
    assert result["filename"] == "report.pdf"
    assert result["file_type"] == "pdf"
    assert result["total_chunks"] == 1
    assert result["stored_chunks"] == 1
    assert result["status"] == "indexed"

    mock_process.assert_called_once_with("report.pdf")
    mock_create_chunks.assert_called_once_with(
        mock_process.return_value
    )
    mock_embed.assert_called_once_with(owned_chunks)
    mock_vector_store.add_chunks.assert_called_once_with(
        embedded_chunks
    )


@patch("app.services.indexing.process_document")
@patch("app.services.indexing.create_document_chunks")
def test_index_document_with_no_chunks(
    mock_create_chunks,
    mock_process,
    indexing_service,
):
    mock_process.return_value = {
        "filename": "empty.txt",
        "file_type": "txt",
        "full_text": "",
    }

    mock_create_chunks.return_value = []

    with pytest.raises(
        ValueError,
        match="No text chunks were generated",
    ):
        indexing_service.index_document(
            "empty.txt",
            owner_id=TEST_OWNER_ID,
        )


@patch("app.services.indexing.process_document")
def test_document_processing_error_is_propagated(
    mock_process,
    indexing_service,
):
    mock_process.side_effect = ValueError(
        "Document processing failed"
    )

    with pytest.raises(
        ValueError,
        match="Document processing failed",
    ):
        indexing_service.index_document(
            "invalid.pdf",
            owner_id=TEST_OWNER_ID,
        )


def test_indexing_returns_actual_stored_chunk_count(
    indexing_service,
    mock_vector_store,
):
    with patch(
        "app.services.indexing.process_document"
    ) as mock_process, patch(
        "app.services.indexing.create_document_chunks"
    ) as mock_create, patch(
        "app.services.indexing.embed_chunks"
    ) as mock_embed:

        mock_process.return_value = {
            "filename": "report.pdf",
            "file_type": "pdf",
            "full_text": "Sample text.",
        }

        chunks = [
            {
                "document_id": "doc_123",
                "filename": "report.pdf",
                "file_type": "pdf",
                "chunk_index": 0,
                "page_number": 1,
                "text": "Sample text.",
            },
            {
                "document_id": "doc_123",
                "filename": "report.pdf",
                "file_type": "pdf",
                "chunk_index": 1,
                "page_number": 1,
                "text": "More sample text.",
            },
        ]

        owned_chunks = [
            {
                **chunk,
                "owner_id": TEST_OWNER_ID,
            }
            for chunk in chunks
        ]

        mock_create.return_value = chunks
        mock_embed.return_value = [
            {
                **chunk,
                "embedding": [0.1, 0.2, 0.3],
            }
            for chunk in owned_chunks
        ]

        mock_vector_store.add_chunks.return_value = 2

        result = indexing_service.index_document(
            "report.pdf",
            owner_id=TEST_OWNER_ID,
        )

        assert result["total_chunks"] == 2
        assert result["stored_chunks"] == 2
        assert result["owner_id"] == TEST_OWNER_ID

        mock_embed.assert_called_once_with(owned_chunks)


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
def test_index_document_rejects_invalid_owner(
    indexing_service,
    owner_id,
):
    with pytest.raises(
        ValueError,
        match="A valid document owner is required",
    ):
        indexing_service.index_document(
            "report.pdf",
            owner_id=owner_id,
    )


@patch("app.services.indexing.embed_chunks")
@patch("app.services.indexing.create_document_chunks")
@patch("app.services.indexing.process_document")
def test_owner_id_is_added_to_every_chunk(
    mock_process,
    mock_create_chunks,
    mock_embed,
    indexing_service,
    mock_vector_store,
):
    mock_process.return_value = {
        "filename": "multi_chunk.pdf",
        "file_type": "pdf",
        "full_text": "First chunk. Second chunk.",
    }

    chunks = [
        {
            "document_id": "doc_456",
            "filename": "multi_chunk.pdf",
            "file_type": "pdf",
            "chunk_index": 0,
            "text": "First chunk.",
        },
        {
            "document_id": "doc_456",
            "filename": "multi_chunk.pdf",
            "file_type": "pdf",
            "chunk_index": 1,
            "text": "Second chunk.",
        },
    ]

    mock_create_chunks.return_value = chunks
    mock_embed.side_effect = lambda received_chunks: [
        {
            **chunk,
            "embedding": [0.1, 0.2, 0.3],
        }
        for chunk in received_chunks
    ]

    mock_vector_store.add_chunks.return_value = 2

    indexing_service.index_document(
        "multi_chunk.pdf",
        owner_id=TEST_OWNER_ID,
    )

    embedded_chunks = mock_vector_store.add_chunks.call_args.args[0]

    assert len(embedded_chunks) == 2

    for chunk in embedded_chunks:
        assert chunk["owner_id"] == TEST_OWNER_ID

    assert embedded_chunks[0]["chunk_index"] == 0
    assert embedded_chunks[1]["chunk_index"] == 1
