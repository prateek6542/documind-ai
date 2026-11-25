
from unittest.mock import Mock, patch

import pytest

from app.services.indexing import DocumentIndexingService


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

    embedded_chunks = [
        {
            **chunks[0],
            "embedding": [0.1, 0.2, 0.3],
        }
    ]

    mock_create_chunks.return_value = chunks
    mock_embed.return_value = embedded_chunks
    mock_vector_store.add_chunks.return_value = 1

    service = indexing_service

    result = service.index_document("report.pdf")

    assert result["document_id"] == "doc_123"
    assert result["filename"] == "report.pdf"
    assert result["file_type"] == "pdf"
    assert result["total_chunks"] == 1
    assert result["stored_chunks"] == 1
    assert result["status"] == "indexed"

    mock_process.assert_called_once_with("report.pdf")
    mock_create_chunks.assert_called_once()
    mock_embed.assert_called_once_with(chunks)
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
        indexing_service.index_document("empty.txt")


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
        indexing_service.index_document("invalid.pdf")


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

        mock_create.return_value = chunks
        mock_embed.return_value = [
            {**chunk, "embedding": [0.1, 0.2, 0.3]}
            for chunk in chunks
        ]

        mock_vector_store.add_chunks.return_value = 2

        result = indexing_service.index_document("report.pdf")

        assert result["total_chunks"] == 2
        assert result["stored_chunks"] == 2
