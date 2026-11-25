
from app.services.chunking import create_document_chunks


def test_pdf_chunk_metadata():
    document = {
        "filename": "report.pdf",
        "file_type": "pdf",
        "full_text": "Page one content. Page two content.",
        "extracted_pages": [
            {
                "page_number": 1,
                "text": "Page one content.",
            },
            {
                "page_number": 2,
                "text": "Page two content.",
            },
        ],
    }

    result = create_document_chunks(
        document,
        document_id="doc_123",
    )

    assert len(result) == 2

    assert result[0]["document_id"] == "doc_123"
    assert result[0]["filename"] == "report.pdf"
    assert result[0]["file_type"] == "pdf"
    assert result[0]["chunk_index"] == 0
    assert result[0]["page_number"] == 1

    assert result[1]["chunk_index"] == 1
    assert result[1]["page_number"] == 2


def test_txt_chunk_metadata():
    document = {
        "filename": "notes.txt",
        "file_type": "txt",
        "full_text": "This is a sample text document.",
        "extracted_pages": [],
    }

    result = create_document_chunks(document)

    assert len(result) == 1
    assert result[0]["filename"] == "notes.txt"
    assert result[0]["file_type"] == "txt"
    assert result[0]["page_number"] is None
    assert result[0]["text"] == "This is a sample text document."
    assert result[0]["document_id"]


def test_docx_chunk_metadata():
    document = {
        "filename": "notes.docx",
        "file_type": "docx",
        "full_text": "This is a Word document.",
        "extracted_pages": [],
    }

    result = create_document_chunks(
        document,
        document_id="doc_456",
    )

    assert result[0]["document_id"] == "doc_456"
    assert result[0]["filename"] == "notes.docx"
    assert result[0]["page_number"] is None


def test_chunk_indexes_are_sequential():
    document = {
        "filename": "large.txt",
        "file_type": "txt",
        "full_text": " ".join(["DocuMind"] * 100),
        "extracted_pages": [],
    }

    result = create_document_chunks(
        document,
        chunk_size=100,
        overlap=20,
    )

    indexes = [chunk["chunk_index"] for chunk in result]

    assert indexes == list(range(len(result)))


def test_each_chunk_has_required_metadata():
    document = {
        "filename": "report.pdf",
        "file_type": "pdf",
        "full_text": "Sample content.",
        "extracted_pages": [
            {
                "page_number": 1,
                "text": "Sample content.",
            }
        ],
    }

    result = create_document_chunks(document)

    required_fields = {
        "document_id",
        "filename",
        "file_type",
        "chunk_index",
        "page_number",
        "text",
    }

    for chunk in result:
        assert required_fields.issubset(chunk.keys())


def test_missing_filename():
    document = {
        "file_type": "txt",
        "full_text": "Sample content.",
    }

    try:
        create_document_chunks(document)
        assert False, "Expected ValueError"
    except ValueError as error:
        assert "filename" in str(error).lower()
