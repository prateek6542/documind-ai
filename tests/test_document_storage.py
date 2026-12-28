
from pathlib import Path

import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models import Document, User
from app.services.document_storage import (
    DocumentStorageService,
    DocumentStorageError,
)


TEST_OWNER_ID = "test-owner-123"
OTHER_OWNER_ID = "other-owner-456"


@pytest.fixture
def storage_setup(tmp_path):
    """Create an isolated SQLite database and test users for each test."""

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    test_session_factory = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
    )

    with test_session_factory() as db:
        db.add_all([
            User(
                user_id=TEST_OWNER_ID,
                email="owner@example.com",
                hashed_password="test-hash",
                role="user",
                is_active=True,
            ),
            User(
                user_id=OTHER_OWNER_ID,
                email="other@example.com",
                hashed_password="test-hash",
                role="user",
                is_active=True,
            ),
        ])
        db.commit()

    storage = DocumentStorageService(
        storage_dir=str(tmp_path / "uploads"),
        session_factory=test_session_factory,
    )

    yield storage, test_session_factory

    engine.dispose()


def test_save_document_successfully(storage_setup, tmp_path):
    storage, _ = storage_setup

    source = tmp_path / "company_report.txt"
    source.write_text(
        "Company revenue was 50 million rupees.",
        encoding="utf-8",
    )

    result = storage.save_document(
        source_path=source,
        original_filename="company_report.txt",
        owner_id=TEST_OWNER_ID,
    )

    assert result["filename"] == "company_report.txt"
    assert result["file_type"] == "txt"
    assert result["file_size"] == source.stat().st_size
    assert result["status"] == "uploaded"

    stored_file = Path(result["file_path"])

    assert stored_file.exists()
    assert stored_file.read_text(encoding="utf-8") == (
        source.read_text(encoding="utf-8")
    )


def test_document_metadata_is_saved(storage_setup, tmp_path):
    storage, session_factory = storage_setup

    source = tmp_path / "report.pdf"
    source.write_bytes(b"%PDF-test-content")

    result = storage.save_document(
        source,
        "report.pdf",
        TEST_OWNER_ID,
    )

    with session_factory() as db:
        saved_document = db.get(
            Document,
            result["document_id"],
        )

    assert saved_document is not None
    assert saved_document.filename == "report.pdf"
    assert saved_document.file_type == "pdf"
    assert saved_document.status == "uploaded"
    assert saved_document.owner_id == TEST_OWNER_ID


def test_get_document_by_id(storage_setup, tmp_path):
    storage, _ = storage_setup

    source = tmp_path / "report.txt"
    source.write_text("Test document", encoding="utf-8")

    saved = storage.save_document(
        source,
        "report.txt",
        TEST_OWNER_ID,
    )

    result = storage.get_document(
        saved["document_id"],
        TEST_OWNER_ID,
    )

    assert result is not None
    assert result["document_id"] == saved["document_id"]


def test_user_cannot_get_another_users_document(storage_setup, tmp_path):
    storage, _ = storage_setup

    source = tmp_path / "private.txt"
    source.write_text("Private document", encoding="utf-8")

    saved = storage.save_document(
        source,
        "private.txt",
        TEST_OWNER_ID,
    )

    result = storage.get_document(
        saved["document_id"],
        OTHER_OWNER_ID,
    )

    assert result is None


def test_list_documents(storage_setup, tmp_path):
    storage, _ = storage_setup

    for name in ["first.txt", "second.txt"]:
        source = tmp_path / name
        source.write_text("Test content", encoding="utf-8")

        storage.save_document(
            source,
            name,
            TEST_OWNER_ID,
        )

    documents = storage.list_documents(TEST_OWNER_ID)

    assert len(documents) == 2


def test_list_documents_only_returns_owners_documents(
    storage_setup,
    tmp_path,
):
    storage, _ = storage_setup

    first_source = tmp_path / "first.txt"
    first_source.write_text("First user document", encoding="utf-8")

    second_source = tmp_path / "second.txt"
    second_source.write_text("Second user document", encoding="utf-8")

    storage.save_document(
        first_source,
        "first.txt",
        TEST_OWNER_ID,
    )

    storage.save_document(
        second_source,
        "second.txt",
        OTHER_OWNER_ID,
    )

    owner_documents = storage.list_documents(TEST_OWNER_ID)
    other_documents = storage.list_documents(OTHER_OWNER_ID)

    assert len(owner_documents) == 1
    assert owner_documents[0]["filename"] == "first.txt"

    assert len(other_documents) == 1
    assert other_documents[0]["filename"] == "second.txt"


def test_delete_document(storage_setup, tmp_path):
    storage, _ = storage_setup

    source = tmp_path / "report.txt"
    source.write_text("Test document", encoding="utf-8")

    saved = storage.save_document(
        source,
        "report.txt",
        TEST_OWNER_ID,
    )

    stored_file = Path(saved["file_path"])
    assert stored_file.exists()

    deleted = storage.delete_document(
        saved["document_id"],
        TEST_OWNER_ID,
    )

    assert deleted is True
    assert not stored_file.exists()

    assert storage.get_document(
        saved["document_id"],
        TEST_OWNER_ID,
    ) is None


def test_user_cannot_delete_another_users_document(
    storage_setup,
    tmp_path,
):
    storage, _ = storage_setup

    source = tmp_path / "private.txt"
    source.write_text("Private document", encoding="utf-8")

    saved = storage.save_document(
        source,
        "private.txt",
        TEST_OWNER_ID,
    )

    stored_file = Path(saved["file_path"])

    deleted = storage.delete_document(
        saved["document_id"],
        OTHER_OWNER_ID,
    )

    assert deleted is False
    assert stored_file.exists()

    assert storage.get_document(
        saved["document_id"],
        TEST_OWNER_ID,
    ) is not None


def test_delete_nonexistent_document(storage_setup):
    storage, _ = storage_setup

    assert storage.delete_document(
        "unknown-id",
        TEST_OWNER_ID,
    ) is False


def test_reject_unsupported_extension(storage_setup, tmp_path):
    storage, _ = storage_setup

    source = tmp_path / "report.exe"
    source.write_text("Invalid file", encoding="utf-8")

    with pytest.raises(ValueError):
        storage.save_document(
            source,
            "report.exe",
            TEST_OWNER_ID,
        )


def test_reject_empty_document(storage_setup, tmp_path):
    storage, _ = storage_setup

    source = tmp_path / "empty.txt"
    source.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        storage.save_document(
            source,
            "empty.txt",
            TEST_OWNER_ID,
        )


def test_reject_missing_source_file(storage_setup, tmp_path):
    storage, _ = storage_setup

    with pytest.raises(FileNotFoundError):
        storage.save_document(
            tmp_path / "missing.txt",
            "missing.txt",
            TEST_OWNER_ID,
        )


def test_reject_missing_owner_id(storage_setup, tmp_path):
    storage, _ = storage_setup

    source = tmp_path / "report.txt"
    source.write_text("Test content", encoding="utf-8")

    with pytest.raises(ValueError, match="owner"):
        storage.save_document(
            source,
            "report.txt",
            "",
        )


def test_prevent_path_traversal_in_original_filename(
    storage_setup,
    tmp_path,
):
    storage, _ = storage_setup

    source = tmp_path / "report.txt"
    source.write_text("Safe content", encoding="utf-8")

    result = storage.save_document(
        source,
        "../../report.txt",
        TEST_OWNER_ID,
    )

    assert result["filename"] == "report.txt"
    assert Path(result["file_path"]).parent == (
        tmp_path / "uploads"
    )


def test_update_document_status(storage_setup, tmp_path):
    storage, _ = storage_setup

    source = tmp_path / "report.txt"
    source.write_text("Test document", encoding="utf-8")

    saved = storage.save_document(
        source,
        "report.txt",
        TEST_OWNER_ID,
    )

    updated = storage.update_document_status(
        saved["document_id"],
        "indexed",
    )

    assert updated is True

    document = storage.get_document(
        saved["document_id"],
        TEST_OWNER_ID,
    )

    assert document["status"] == "indexed"


def test_reject_invalid_document_status(storage_setup, tmp_path):
    storage, _ = storage_setup

    source = tmp_path / "report.txt"
    source.write_text("Test document", encoding="utf-8")

    saved = storage.save_document(
        source,
        "report.txt",
        TEST_OWNER_ID,
    )

    with pytest.raises(ValueError):
        storage.update_document_status(
            saved["document_id"],
            "unknown",
        )


def test_delete_document_restores_file_if_database_delete_fails(
    storage_setup,
    tmp_path,
    monkeypatch,
):
    storage, session_factory = storage_setup

    source = tmp_path / "report.txt"
    source.write_text(
        "Important document content",
        encoding="utf-8",
    )

    saved = storage.save_document(
        source,
        "report.txt",
        TEST_OWNER_ID,
    )

    document_id = saved["document_id"]
    original_file = Path(saved["file_path"])

    assert original_file.exists()

    def failing_commit(self):
        raise RuntimeError("Simulated database commit failure")

    monkeypatch.setattr(Session, "commit", failing_commit)

    with pytest.raises(DocumentStorageError):
        storage.delete_document(
            document_id,
            TEST_OWNER_ID,
        )

    assert original_file.exists()

    assert original_file.read_text(encoding="utf-8") == (
        "Important document content"
    )

    with session_factory() as db:
        document = db.get(Document, document_id)

    assert document is not None
    assert document.status == "uploaded"
    assert document.owner_id == TEST_OWNER_ID
