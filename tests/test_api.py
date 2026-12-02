
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from app.main import UPLOAD_DIR, app


client = TestClient(app)


@pytest.fixture
def mocked_services(monkeypatch):
    """Mock storage and indexing so API tests remain isolated."""

    document_id = "test-document-123"

    def mock_save_document(source_path, original_filename):
        extension = Path(original_filename).suffix.lower()

        return {
            "document_id": document_id,
            "filename": original_filename,
            "stored_filename": f"{document_id}{extension}",
            "file_type": extension.lstrip("."),
            "file_size": Path(source_path).stat().st_size,
            "file_path": f"uploads/{document_id}{extension}",
            "status": "uploaded",
        }

    def mock_index_document(file_path, document_id):
        extension = Path(file_path).suffix.lower()

        return {
            "document_id": document_id,
            "filename": f"test{extension}",
            "file_type": extension.lstrip("."),
            "total_chunks": 2,
            "stored_chunks": 2,
            "status": "indexed",
        }

    save_mock = Mock(side_effect=mock_save_document)
    update_status_mock = Mock(return_value=True)
    delete_mock = Mock(return_value=True)
    index_mock = Mock(side_effect=mock_index_document)

    get_document_mock = Mock(return_value=None)
    list_documents_mock = Mock(return_value=[])
    vector_delete_mock = Mock()

    monkeypatch.setattr(
        "app.main.document_storage_service.save_document",
        save_mock,
    )

    monkeypatch.setattr(
        "app.main.document_storage_service.update_document_status",
        update_status_mock,
    )

    monkeypatch.setattr(
        "app.main.document_storage_service.delete_document",
        delete_mock,
    )

    monkeypatch.setattr(
        "app.main.document_storage_service.get_document",
        get_document_mock,
    )

    monkeypatch.setattr(
        "app.main.document_storage_service.list_documents",
        list_documents_mock,
    )

    monkeypatch.setattr(
        "app.main.indexing_service.index_document",
        index_mock,
    )

    monkeypatch.setattr(
        "app.main.indexing_service.vector_store.delete_document",
        vector_delete_mock,
    )

    return {
        "document_id": document_id,
        "save": save_mock,
        "update_status": update_status_mock,
        "delete": delete_mock,
        "get": get_document_mock,
        "list": list_documents_mock,
        "index": index_mock,
        "vector_delete": vector_delete_mock,
    }


def create_test_docx():
    """Create a minimal valid DOCX file in memory."""

    buffer = BytesIO()

    with ZipFile(buffer, "w") as docx:
        docx.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/'
            'wordprocessingml/2006/main">'
            '<w:body><w:p><w:r><w:t>Test DOCX content</w:t>'
            '</w:r></w:p></w:body></w:document>',
        )

    return buffer.getvalue()


# --------------------------------------------------
# Basic API tests
# --------------------------------------------------

def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to DocuMind AI"
    }


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


# --------------------------------------------------
# Document upload tests
# --------------------------------------------------

def test_pdf_upload(mocked_services):
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "test.pdf",
                b"%PDF-1.4 test content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["document_id"] == mocked_services["document_id"]
    assert result["file_type"] == "pdf"
    assert result["status"] == "indexed"
    assert result["total_chunks"] == 2

    mocked_services["save"].assert_called_once()
    mocked_services["index"].assert_called_once()

    indexing_call = mocked_services["index"].call_args

    assert indexing_call.kwargs["document_id"] == (
        mocked_services["document_id"]
    )


def test_docx_upload(mocked_services):
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "test.docx",
                create_test_docx(),
                (
                    "application/vnd.openxmlformats-officedocument."
                    "wordprocessingml.document"
                ),
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["file_type"] == "docx"
    assert response.json()["status"] == "indexed"


def test_txt_upload(mocked_services):
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "test.txt",
                b"Test TXT content",
                "text/plain",
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["file_type"] == "txt"
    assert response.json()["status"] == "indexed"


def test_unsupported_file():
    response = client.post(
        "/documents/upload",
        files={
            "file": ("test.png", b"fake image", "image/png")
        },
    )

    assert response.status_code == 400


def test_empty_file():
    response = client.post(
        "/documents/upload",
        files={
            "file": ("empty.pdf", b"", "application/pdf")
        },
    )

    assert response.status_code == 400


def test_fake_pdf():
    response = client.post(
        "/documents/upload",
        files={
            "file": ("fake.pdf", b"Not a PDF", "application/pdf")
        },
    )

    assert response.status_code == 422


def test_fake_docx():
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "fake.docx",
                b"Not a DOCX",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 422


def test_file_size_limit():
    large_content = b"A" * (10 * 1024 * 1024 + 1)

    response = client.post(
        "/documents/upload",
        files={
            "file": ("large.txt", large_content, "text/plain")
        },
    )

    assert response.status_code == 413


def test_upload_cleanup(mocked_services):
    existing_files = set(UPLOAD_DIR.iterdir())

    response = client.post(
        "/documents/upload",
        files={
            "file": ("test.txt", b"Test content", "text/plain")
        },
    )

    assert response.status_code == 200
    assert set(UPLOAD_DIR.iterdir()) == existing_files


def test_indexing_failure_removes_stored_document(
    mocked_services,
):
    mocked_services["index"].side_effect = RuntimeError(
        "Indexing failed"
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": ("test.txt", b"Test content", "text/plain")
        },
    )

    assert response.status_code == 500

    mocked_services["delete"].assert_called_once_with(
        mocked_services["document_id"]
    )


def test_document_status_updated_during_upload(
    mocked_services,
):
    response = client.post(
        "/documents/upload",
        files={
            "file": ("test.txt", b"Test content", "text/plain")
        },
    )

    assert response.status_code == 200

    assert mocked_services["update_status"].call_count == 2

    calls = mocked_services["update_status"].call_args_list

    assert calls[0].args == (
        mocked_services["document_id"],
        "indexing",
    )

    assert calls[1].args == (
        mocked_services["document_id"],
        "indexed",
    )


# --------------------------------------------------
# Document management API tests
# --------------------------------------------------

def test_list_documents(mocked_services):
    mocked_services["list"].return_value = [
        {
            "document_id": "doc-123",
            "filename": "company_report.pdf",
            "stored_filename": "internal-file.pdf",
            "file_type": "pdf",
            "file_size": 5000,
            "file_path": "C:/private/uploads/internal-file.pdf",
            "status": "indexed",
            "created_at": "2026-12-01T10:00:00+00:00",
        }
    ]

    response = client.get("/documents")

    assert response.status_code == 200

    result = response.json()

    assert result["total_documents"] == 1
    assert len(result["documents"]) == 1

    document = result["documents"][0]

    assert document["document_id"] == "doc-123"
    assert document["filename"] == "company_report.pdf"
    assert document["status"] == "indexed"

    # Internal storage information must not be exposed.
    assert "file_path" not in document
    assert "stored_filename" not in document


def test_get_document_successfully(mocked_services):
    mocked_services["get"].return_value = {
        "document_id": "doc-123",
        "filename": "company_report.pdf",
        "stored_filename": "internal-file.pdf",
        "file_type": "pdf",
        "file_size": 5000,
        "file_path": "C:/private/uploads/internal-file.pdf",
        "status": "indexed",
        "created_at": "2026-12-01T10:00:00+00:00",
    }

    response = client.get("/documents/doc-123")

    assert response.status_code == 200

    result = response.json()

    assert result["document_id"] == "doc-123"
    assert result["filename"] == "company_report.pdf"
    assert result["file_type"] == "pdf"

    assert "file_path" not in result
    assert "stored_filename" not in result


def test_get_nonexistent_document(mocked_services):
    mocked_services["get"].return_value = None

    response = client.get("/documents/unknown-id")

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."


def test_delete_document_successfully(mocked_services):
    mocked_services["get"].return_value = {
        "document_id": "doc-123",
        "filename": "company_report.pdf",
    }

    mocked_services["delete"].return_value = True

    response = client.delete("/documents/doc-123")

    assert response.status_code == 200

    result = response.json()

    assert result["document_id"] == "doc-123"
    assert result["status"] == "deleted"

    mocked_services["vector_delete"].assert_called_once_with(
        "doc-123"
    )

    mocked_services["delete"].assert_called_once_with(
        "doc-123"
    )


def test_delete_nonexistent_document(mocked_services):
    mocked_services["get"].return_value = None

    response = client.delete("/documents/unknown-id")

    assert response.status_code == 404

    mocked_services["vector_delete"].assert_not_called()
    mocked_services["delete"].assert_not_called()


def test_delete_document_handles_vector_store_failure(
    mocked_services,
):
    mocked_services["get"].return_value = {
        "document_id": "doc-123",
        "filename": "company_report.pdf",
    }

    mocked_services["vector_delete"].side_effect = RuntimeError(
        "ChromaDB unavailable"
    )

    response = client.delete("/documents/doc-123")

    assert response.status_code == 500

    # Do not delete the permanent file if vector deletion fails.
    mocked_services["delete"].assert_not_called()


def test_delete_document_handles_metadata_deletion_failure(
    mocked_services,
):
    mocked_services["get"].return_value = {
        "document_id": "doc-123",
        "filename": "company_report.pdf",
    }

    mocked_services["delete"].side_effect = RuntimeError(
        "Database deletion failed"
    )

    response = client.delete("/documents/doc-123")

    assert response.status_code == 500

    # Vector deletion was attempted first.
    mocked_services["vector_delete"].assert_called_once_with(
        "doc-123"
    )

    # Metadata deletion was attempted.
    mocked_services["delete"].assert_called_once_with(
        "doc-123"
    )
    mocked_services["update_status"].assert_called_once_with(
    "doc-123",
    "failed",
    )