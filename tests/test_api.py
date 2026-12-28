
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from app.main import UPLOAD_DIR, app
from app.models import User
from app.services.auth import get_current_user


client = TestClient(app)

TEST_USER_ID = "test-user-123"


@pytest.fixture
def mocked_services(monkeypatch):
    """Mock storage, authentication and Celery task submission."""

    document_id = "test-document-123"

    test_user = User(
        user_id=TEST_USER_ID,
        email="test@example.com",
        hashed_password="not-used-in-this-test",
        role="user",
        is_active=True,
        created_at=datetime.now(timezone.utc),
    )

    app.dependency_overrides[get_current_user] = lambda: test_user

    def mock_save_document(
        source_path,
        original_filename,
        owner_id,
    ):
        extension = Path(original_filename).suffix.lower()

        return {
            "document_id": document_id,
            "filename": original_filename,
            "stored_filename": f"{document_id}{extension}",
            "file_type": extension.lstrip("."),
            "file_size": Path(source_path).stat().st_size,
            "file_path": f"uploads/{document_id}{extension}",
            "status": "uploaded",
            "owner_id": owner_id,
        }

    save_mock = Mock(side_effect=mock_save_document)
    update_status_mock = Mock(return_value=True)
    delete_mock = Mock(return_value=True)

    get_document_mock = Mock(return_value=None)
    list_documents_mock = Mock(return_value=[])
    vector_delete_mock = Mock()

    queue_mock = Mock(
        return_value=Mock(id="test-celery-task-123")
    )

    answer_mock = Mock(
        return_value={
            "question": "What was the revenue growth?",
            "answer": "Revenue increased by 25 percent. [Source 1]",
            "sources": [
                {
                    "source": "Source 1",
                    "filename": "company_report.pdf",
                    "page_number": 1,
                    "chunk_id": "doc-123_0",
                    "similarity_score": 0.95,
                    "text": "Revenue increased by 25 percent.",
                }
            ],
            "status": "success",
        }
    )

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
        "app.main.index_document_task.delay",
        queue_mock,
    )
    monkeypatch.setattr(
        "app.main.answer_generation_service.generate_answer",
        answer_mock,
    )
    monkeypatch.setattr(
        "app.main.indexing_service.vector_store.delete_document",
        vector_delete_mock,
    )

    yield {
        "document_id": document_id,
        "user_id": TEST_USER_ID,
        "save": save_mock,
        "update_status": update_status_mock,
        "delete": delete_mock,
        "get": get_document_mock,
        "list": list_documents_mock,
        "queue": queue_mock,
        "answer": answer_mock,
        "vector_delete": vector_delete_mock,
    }

    app.dependency_overrides.pop(get_current_user, None)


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


def test_document_endpoints_require_authentication():
    """Document endpoints must reject requests without a JWT."""

    app.dependency_overrides.pop(get_current_user, None)

    responses = [
        client.get("/documents"),
        client.get("/documents/test-document-123"),
        client.post(
            "/documents/test-document-123/ask",
            json={"question": "What is this document about?"},
        ),
        client.delete("/documents/test-document-123"),
        client.post(
            "/documents/upload",
            files={
                "file": ("test.txt", b"Test content", "text/plain")
            },
        ),
    ]

    assert all(response.status_code == 401 for response in responses)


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

    assert response.status_code == 202

    result = response.json()

    assert result["document_id"] == mocked_services["document_id"]
    assert result["file_type"] == "pdf"
    assert result["status"] == "uploaded"
    assert result["task_id"] == "test-celery-task-123"

    mocked_services["save"].assert_called_once()

    save_arguments = mocked_services["save"].call_args.kwargs
    assert save_arguments["owner_id"] == TEST_USER_ID

    mocked_services["queue"].assert_called_once_with(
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

    assert response.status_code == 202
    assert response.json()["file_type"] == "docx"
    assert response.json()["status"] == "uploaded"

    mocked_services["queue"].assert_called_once_with(
        mocked_services["document_id"]
    )


def test_txt_upload(mocked_services):
    response = client.post(
        "/documents/upload",
        files={
            "file": ("test.txt", b"Test TXT content", "text/plain")
        },
    )

    assert response.status_code == 202
    assert response.json()["file_type"] == "txt"
    assert response.json()["status"] == "uploaded"

    mocked_services["queue"].assert_called_once_with(
        mocked_services["document_id"]
    )


def test_unsupported_file(mocked_services):
    response = client.post(
        "/documents/upload",
        files={
            "file": ("test.png", b"fake image", "image/png")
        },
    )

    assert response.status_code == 400


def test_empty_file(mocked_services):
    response = client.post(
        "/documents/upload",
        files={
            "file": ("empty.pdf", b"", "application/pdf")
        },
    )

    assert response.status_code == 400


def test_fake_pdf(mocked_services):
    response = client.post(
        "/documents/upload",
        files={
            "file": ("fake.pdf", b"Not a PDF", "application/pdf")
        },
    )

    assert response.status_code == 422


def test_fake_docx(mocked_services):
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


def test_file_size_limit(mocked_services):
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

    assert response.status_code == 202
    assert set(UPLOAD_DIR.iterdir()) == existing_files


def test_queue_failure_preserves_uploaded_document(mocked_services):
    mocked_services["queue"].side_effect = RuntimeError(
        "Celery broker unavailable"
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": ("test.txt", b"Test content", "text/plain")
        },
    )

    assert response.status_code == 503
    assert "Document ID:" in response.json()["detail"]

    mocked_services["save"].assert_called_once()
    mocked_services["queue"].assert_called_once()

    # The document is preserved for a future retry.
    mocked_services["delete"].assert_not_called()


def test_document_remains_uploaded_when_task_is_queued(
    mocked_services,
):
    response = client.post(
        "/documents/upload",
        files={
            "file": ("test.txt", b"Test content", "text/plain")
        },
    )

    assert response.status_code == 202
    assert response.json()["status"] == "uploaded"

    # The Celery worker manages indexing status transitions.
    mocked_services["update_status"].assert_not_called()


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

    assert "file_path" not in document
    assert "stored_filename" not in document

    mocked_services["list"].assert_called_once_with(
        owner_id=TEST_USER_ID
    )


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

    mocked_services["get"].assert_called_once_with(
        document_id="doc-123",
        owner_id=TEST_USER_ID,
    )


def test_get_nonexistent_document(mocked_services):
    mocked_services["get"].return_value = None

    response = client.get("/documents/unknown-id")

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."


def test_ask_document_successfully(mocked_services):
    mocked_services["get"].return_value = {
        "document_id": "doc-123",
        "filename": "company_report.pdf",
        "status": "indexed",
    }

    response = client.post(
        "/documents/doc-123/ask",
        json={
            "question": "What was the revenue growth?",
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "success"
    assert result["answer"] == (
        "Revenue increased by 25 percent. [Source 1]"
    )
    assert result["sources"][0]["filename"] == "company_report.pdf"

    mocked_services["get"].assert_called_once_with(
        document_id="doc-123",
        owner_id=TEST_USER_ID,
    )

    mocked_services["answer"].assert_called_once_with(
        question="What was the revenue growth?",
        owner_id=TEST_USER_ID,
        top_k=3,
        document_id="doc-123",
    )


def test_ask_document_with_custom_top_k(mocked_services):
    mocked_services["get"].return_value = {
        "document_id": "doc-123",
        "filename": "company_report.pdf",
        "status": "indexed",
    }

    response = client.post(
        "/documents/doc-123/ask",
        json={
            "question": "Summarize the report.",
            "top_k": 5,
        },
    )

    assert response.status_code == 200

    mocked_services["answer"].assert_called_once_with(
        question="Summarize the report.",
        owner_id=TEST_USER_ID,
        top_k=5,
        document_id="doc-123",
    )


def test_ask_nonexistent_document(mocked_services):
    mocked_services["get"].return_value = None

    response = client.post(
        "/documents/unknown-id/ask",
        json={"question": "What is this document about?"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."
    mocked_services["answer"].assert_not_called()


def test_ask_document_before_indexing_is_complete(mocked_services):
    mocked_services["get"].return_value = {
        "document_id": "doc-123",
        "filename": "company_report.pdf",
        "status": "indexing",
    }

    response = client.post(
        "/documents/doc-123/ask",
        json={"question": "What is this document about?"},
    )

    assert response.status_code == 409
    assert "not indexed yet" in response.json()["detail"]
    mocked_services["answer"].assert_not_called()


def test_ask_document_rejects_whitespace_question(mocked_services):
    mocked_services["get"].return_value = {
        "document_id": "doc-123",
        "filename": "company_report.pdf",
        "status": "indexed",
    }

    response = client.post(
        "/documents/doc-123/ask",
        json={"question": "   "},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Question cannot be empty."
    mocked_services["answer"].assert_not_called()


def test_ask_document_rejects_invalid_top_k(mocked_services):
    mocked_services["get"].return_value = {
        "document_id": "doc-123",
        "filename": "company_report.pdf",
        "status": "indexed",
    }

    response = client.post(
        "/documents/doc-123/ask",
        json={
            "question": "What is this document about?",
            "top_k": 0,
        },
    )

    assert response.status_code == 422
    mocked_services["answer"].assert_not_called()


def test_ask_document_handles_answer_generation_failure(
    mocked_services,
):
    mocked_services["get"].return_value = {
        "document_id": "doc-123",
        "filename": "company_report.pdf",
        "status": "indexed",
    }

    mocked_services["answer"].side_effect = RuntimeError(
        "Local language model unavailable"
    )

    response = client.post(
        "/documents/doc-123/ask",
        json={"question": "What is this document about?"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "An error occurred while generating the answer."
    )

    mocked_services["answer"].assert_called_once_with(
        question="What is this document about?",
        owner_id=TEST_USER_ID,
        top_k=3,
        document_id="doc-123",
    )


# --------------------------------------------------
# Document deletion tests
# --------------------------------------------------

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

    mocked_services["get"].assert_called_once_with(
        document_id="doc-123",
        owner_id=TEST_USER_ID,
    )

    mocked_services["vector_delete"].assert_called_once_with(
        "doc-123"
    )

    mocked_services["delete"].assert_called_once_with(
        document_id="doc-123",
        owner_id=TEST_USER_ID,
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

    mocked_services["vector_delete"].assert_called_once_with(
        "doc-123"
    )

    mocked_services["delete"].assert_called_once_with(
        document_id="doc-123",
        owner_id=TEST_USER_ID,
    )

    mocked_services["update_status"].assert_called_once_with(
        "doc-123",
        "failed",
    )
