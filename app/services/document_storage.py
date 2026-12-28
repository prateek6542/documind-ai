
import logging
import os
import shutil
from pathlib import Path
from typing import Callable
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models import Document


logger = logging.getLogger(__name__)


class DocumentStorageError(Exception):
    """Raised when document storage operations fail."""


class DocumentStorageService:
    ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
    ALLOWED_STATUSES = {"uploaded", "indexing", "indexed", "failed"}

    def __init__(
        self,
        storage_dir: str = "uploads",
        session_factory: Callable[[], Session] | None = None,
    ):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.session_factory = session_factory or SessionLocal

    @staticmethod
    def _safe_original_filename(filename: str) -> str:
        """Remove directory components from the original filename."""
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("A valid original filename is required.")

        normalized = filename.replace("\\", "/")
        safe_filename = normalized.rsplit("/", 1)[-1]

        if safe_filename in {"", ".", ".."}:
            raise ValueError("Invalid original filename.")

        return safe_filename

    @staticmethod
    def _document_to_dict(document: Document) -> dict:
        """Convert a SQLAlchemy document model into a dictionary."""
        return {
            "document_id": document.document_id,
            "filename": document.filename,
            "stored_filename": document.stored_filename,
            "file_type": document.file_type,
            "file_size": document.file_size,
            "file_path": document.file_path,
            "status": document.status,
            "owner_id": document.owner_id,
            "created_at": document.created_at.isoformat(),
        }

    def save_document(
        self,
        source_path: str,
        original_filename: str,
        owner_id: str,
    ) -> dict:
        """Save a document and associate it with its owning user."""
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("A valid document owner is required.")

        source = Path(source_path)

        if not source.exists() or not source.is_file():
            raise FileNotFoundError("Source document does not exist.")

        filename = self._safe_original_filename(original_filename)
        extension = Path(filename).suffix.lower()

        if extension not in self.ALLOWED_EXTENSIONS:
            raise ValueError("Unsupported document type.")

        file_type = extension.lstrip(".")
        file_size = source.stat().st_size

        if file_size <= 0:
            raise ValueError("Cannot save an empty document.")

        document_id = uuid4().hex
        stored_filename = f"{uuid4().hex}{extension}"
        destination = self.storage_dir / stored_filename

        try:
            shutil.copy2(source, destination)

            document = Document(
                document_id=document_id,
                filename=filename,
                stored_filename=stored_filename,
                file_type=file_type,
                file_size=file_size,
                file_path=str(destination.resolve()),
                status="uploaded",
                owner_id=owner_id,
            )

            with self.session_factory() as db:
                db.add(document)
                db.commit()
                db.refresh(document)
                return self._document_to_dict(document)

        except Exception as error:
            destination.unlink(missing_ok=True)

            if isinstance(error, (ValueError, FileNotFoundError)):
                raise

            raise DocumentStorageError(
                "Could not save document metadata."
            ) from error

    def get_document(
        self,
        document_id: str,
        owner_id: str,
    ) -> dict | None:
        """Retrieve a document only if it belongs to the specified user."""
        try:
            with self.session_factory() as db:
                statement = select(Document).where(
                    Document.document_id == document_id,
                    Document.owner_id == owner_id,
                )
                document = db.scalar(statement)

                if document is None:
                    return None

                return self._document_to_dict(document)

        except SQLAlchemyError as error:
            raise DocumentStorageError(
                "Could not retrieve document."
            ) from error

    def get_document_internal(self, document_id: str) -> dict | None:
        """
        Retrieve document metadata for trusted internal services.

        This method deliberately does not apply an owner filter.
        Do not expose it through an unauthenticated API endpoint.
        """
        try:
            with self.session_factory() as db:
                document = db.get(Document, document_id)

                if document is None:
                    return None

                return self._document_to_dict(document)

        except SQLAlchemyError as error:
            raise DocumentStorageError(
                "Could not retrieve document."
            ) from error

    def list_documents(self, owner_id: str) -> list[dict]:
        """Return only the specified user's documents, newest first."""
        try:
            with self.session_factory() as db:
                statement = (
                    select(Document)
                    .where(Document.owner_id == owner_id)
                    .order_by(Document.created_at.desc())
                )

                documents = db.scalars(statement).all()

                return [
                    self._document_to_dict(document)
                    for document in documents
                ]

        except SQLAlchemyError as error:
            raise DocumentStorageError(
                "Could not list documents."
            ) from error

    def update_document_status(
        self,
        document_id: str,
        status: str,
    ) -> bool:
        """Update a document's processing status for internal services."""
        if status not in self.ALLOWED_STATUSES:
            raise ValueError("Invalid document status.")

        try:
            with self.session_factory() as db:
                document = db.get(Document, document_id)

                if document is None:
                    return False

                document.status = status
                db.commit()
                return True

        except SQLAlchemyError as error:
            raise DocumentStorageError(
                "Could not update document status."
            ) from error

    def delete_document(
        self,
        document_id: str,
        owner_id: str,
    ) -> bool:
        """
        Delete a document only if it belongs to the specified user.

        The physical file is moved to quarantine before metadata deletion.
        If database deletion fails, the physical file is restored.
        """
        quarantine_path = None
        original_path = None
        file_moved = False

        try:
            with self.session_factory() as db:
                statement = select(Document).where(
                    Document.document_id == document_id,
                    Document.owner_id == owner_id,
                )
                document = db.scalar(statement)

                if document is None:
                    return False

                stored_filename = document.stored_filename

                if (
                    not isinstance(stored_filename, str)
                    or Path(stored_filename).name != stored_filename
                ):
                    raise DocumentStorageError(
                        "Invalid stored filename in document metadata."
                    )

                original_path = self.storage_dir / stored_filename

                quarantine_dir = self.storage_dir / ".trash"
                quarantine_dir.mkdir(parents=True, exist_ok=True)
                quarantine_path = quarantine_dir / stored_filename

                if original_path.exists():
                    os.replace(original_path, quarantine_path)
                    file_moved = True

                db.delete(document)
                db.commit()

            if file_moved:
                try:
                    quarantine_path.unlink(missing_ok=True)
                except OSError:
                    logger.exception(
                        "Document metadata deleted, but quarantined "
                        "file could not be removed: %s",
                        quarantine_path,
                    )

            return True

        except Exception as error:
            if file_moved and quarantine_path and original_path:
                try:
                    if quarantine_path.exists():
                        os.replace(quarantine_path, original_path)
                except OSError:
                    logger.exception(
                        "Could not restore document file after "
                        "deletion failure: %s",
                        document_id,
                    )

            if isinstance(error, DocumentStorageError):
                raise

            raise DocumentStorageError(
                "Could not delete the stored document."
            ) from error


document_storage_service = DocumentStorageService()
