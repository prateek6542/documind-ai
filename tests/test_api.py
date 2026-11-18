
from io import BytesIO
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient

from app.main import UPLOAD_DIR, app

client = TestClient(app)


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


@patch("app.main.process_document")
def test_pdf_upload(mock_process):
    mock_process.return_value = {
        "filename": "test.pdf",
        "file_type": "pdf",
        "total_pages": 1,
        "extracted_pages": [],
        "full_text": "Test PDF content",
    }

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
    assert response.json()["file_type"] == "pdf"


@patch("app.main.process_document")
def test_docx_upload(mock_process):
    mock_process.return_value = {
        "filename": "test.docx",
        "file_type": "docx",
        "total_pages": None,
        "extracted_pages": [],
        "full_text": "Test DOCX content",
    }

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


@patch("app.main.process_document")
def test_txt_upload(mock_process):
    mock_process.return_value = {
        "filename": "test.txt",
        "file_type": "txt",
        "total_pages": None,
        "extracted_pages": [],
        "full_text": "Test TXT content",
    }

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
            "file": ("fake.docx", b"Not a DOCX", "application/octet-stream")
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


def test_upload_cleanup():
    existing_files = set(UPLOAD_DIR.iterdir())

    with patch("app.main.process_document") as mock_process:
        mock_process.return_value = {
            "filename": "cleanup.txt",
            "file_type": "txt",
            "total_pages": None,
            "extracted_pages": [],
            "full_text": "Cleanup test",
        }

        response = client.post(
            "/documents/upload",
            files={
                "file": ("cleanup.txt", b"Cleanup test", "text/plain")
            },
        )

    assert response.status_code == 200
    assert set(UPLOAD_DIR.iterdir()) == existing_files
