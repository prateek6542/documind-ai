
import logging
import zipfile
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.models import User
from app.routers.auth import router as auth_router
from app.services.auth import get_current_user
from app.services.document_processor import DocumentProcessingError
from app.services.document_storage import document_storage_service
from app.services.answer_generation import answer_generation_service
from app.services.indexing import indexing_service
from app.tasks.document_tasks import index_document_task


logger = logging.getLogger(__name__)


app = FastAPI(
    title="DocuMind AI",
    description="An intelligent document research assistant.",
    version="0.1.0",
)

app.include_router(auth_router)


# Temporary upload directory.
# Permanent documents are stored separately in uploads/.
UPLOAD_DIR = Path("uploads/temp")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
CHUNK_SIZE = 1024 * 1024  # 1 MB


class AskDocumentRequest(BaseModel):
    """Request body for asking a question about one document."""

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Question to answer using the selected document.",
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum number of relevant document chunks to retrieve.",
    )


def validate_file_content(file_path: Path, extension: str):
    """Validate the actual content of an uploaded file."""

    if extension == ".pdf":
        with file_path.open("rb") as uploaded_file:
            signature = uploaded_file.read(5)

        if signature != b"%PDF-":
            raise DocumentProcessingError(
                "Invalid PDF file. File content does not match PDF format."
            )

    elif extension == ".docx":
        if not zipfile.is_zipfile(file_path):
            raise DocumentProcessingError(
                "Invalid DOCX file. File is not a valid ZIP archive."
            )

        try:
            with zipfile.ZipFile(file_path, "r") as document:
                if "word/document.xml" not in document.namelist():
                    raise DocumentProcessingError(
                        "Invalid DOCX file. Word document structure is missing."
                    )

                corrupted_file = document.testzip()

                if corrupted_file:
                    raise DocumentProcessingError(
                        "DOCX file is corrupted."
                    )

        except zipfile.BadZipFile as error:
            raise DocumentProcessingError(
                "Invalid or corrupted DOCX file."
            ) from error

    elif extension == ".txt":
        try:
            file_path.read_text(encoding="utf-8-sig")

        except UnicodeDecodeError as error:
            raise DocumentProcessingError(
                "Invalid TXT file. Please upload a UTF-8 encoded text file."
            ) from error


def cleanup_stored_document(
    document_id: str | None,
    owner_id: str,
) -> None:
    """
    Clean up document vectors, metadata and physical file
    when upload fails before background processing is queued.

    The owner filter ensures cleanup cannot delete another
    user's document.
    """

    if document_id is None:
        return

    try:
        indexing_service.vector_store.delete_document(document_id)

    except Exception:
        logger.exception(
            "Failed to clean up ChromaDB vectors for document %s",
            document_id,
        )

        try:
            document_storage_service.update_document_status(
                document_id,
                "failed",
            )
        except Exception:
            logger.exception(
                "Failed to mark document %s as failed",
                document_id,
            )

        return

    try:
        document_storage_service.delete_document(
            document_id=document_id,
            owner_id=owner_id,
        )

    except Exception:
        logger.exception(
            "Failed to clean up stored document %s",
            document_id,
        )

        try:
            document_storage_service.update_document_status(
                document_id,
                "failed",
            )
        except Exception:
            logger.exception(
                "Failed to mark document %s as failed",
                document_id,
            )


def public_document_metadata(document: dict) -> dict:
    """
    Return only safe document metadata.
    Do not expose internal storage paths or stored filenames.
    """

    allowed_fields = {
        "document_id",
        "filename",
        "file_type",
        "file_size",
        "status",
        "created_at",
    }

    return {
        key: value
        for key, value in document.items()
        if key in allowed_fields
    }


@app.get("/")
def home():
    return {"message": "Welcome to DocuMind AI"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.get("/documents")
def list_documents(
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Return only documents belonging to the authenticated user."""

    documents = document_storage_service.list_documents(
        owner_id=current_user.user_id,
    )

    return {
        "total_documents": len(documents),
        "documents": [
            public_document_metadata(document)
            for document in documents
        ],
    }


@app.get("/documents/{document_id}")
def get_document(
    document_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
):
    """Return metadata only if the document belongs to the user."""

    document = document_storage_service.get_document(
        document_id=document_id,
        owner_id=current_user.user_id,
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    return public_document_metadata(document)


@app.post("/documents/{document_id}/ask")
def ask_document(
    document_id: str,
    request: AskDocumentRequest,
    current_user: Annotated[User, Depends(get_current_user)],
):
    """
    Answer a question using only the selected document,
    provided that the document belongs to the authenticated user.
    """

    # Step 1: Verify document ownership.
    document = document_storage_service.get_document(
        document_id=document_id,
        owner_id=current_user.user_id,
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    # Step 2: Only indexed documents can be queried.
    if document.get("status") != "indexed":
        raise HTTPException(
            status_code=409,
            detail=(
                "Document is not indexed yet. "
                "Please wait for indexing to complete before asking questions."
            ),
        )

    # Reject whitespace-only questions.
    if not request.question.strip():
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    # Step 3: Retrieve and generate an answer restricted to this user
    # and the selected document.
    try:
        result = answer_generation_service.generate_answer(
            question=request.question.strip(),
            owner_id=current_user.user_id,
            top_k=request.top_k,
            document_id=document_id,
        )

    except Exception as error:
        logger.exception(
            "Question answering failed for document %s",
            document_id,
        )

        raise HTTPException(
            status_code=500,
            detail="An error occurred while generating the answer.",
        ) from error

    return result


@app.delete("/documents/{document_id}")
def delete_document(
    document_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
):
    """
    Delete a document, its vectors, metadata and physical file.

    Ownership is checked before any vector or file deletion.
    """

    # Step 1: Verify ownership before touching ChromaDB.
    document = document_storage_service.get_document(
        document_id=document_id,
        owner_id=current_user.user_id,
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    # Step 2: Delete vectors from ChromaDB.
    try:
        indexing_service.vector_store.delete_document(document_id)

    except Exception as error:
        logger.exception(
            "Failed to delete ChromaDB vectors for document %s",
            document_id,
        )

        raise HTTPException(
            status_code=500,
            detail="Could not delete document vectors.",
        ) from error

    # Step 3: Delete metadata and physical file.
    try:
        deleted = document_storage_service.delete_document(
            document_id=document_id,
            owner_id=current_user.user_id,
        )

        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            )

    except HTTPException:
        raise

    except Exception as error:
        logger.exception(
            "Failed to delete document metadata for %s",
            document_id,
        )

        # Vectors are already deleted, so mark the remaining
        # document record as failed.
        try:
            document_storage_service.update_document_status(
                document_id,
                "failed",
            )

        except Exception:
            logger.exception(
                "Could not mark document %s as failed",
                document_id,
            )

        raise HTTPException(
            status_code=500,
            detail=(
                "Document vectors were deleted, but metadata "
                "deletion failed. The document was marked as failed."
            ),
        ) from error

    return {
        "message": "Document deleted successfully.",
        "document_id": document_id,
        "status": "deleted",
    }


@app.post("/documents/upload", status_code=202)
async def upload_document(
    file: Annotated[UploadFile, File(...)],
    current_user: Annotated[User, Depends(get_current_user)],
):
    """
    Upload a document and queue its indexing in the background.

    The document is associated with the authenticated user.
    The API returns immediately after successfully submitting
    the indexing task to Celery.
    """

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required.",
        )

    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Upload PDF, DOCX, or TXT.",
        )

    temporary_filename = f"{uuid4().hex}{extension}"
    temporary_path = UPLOAD_DIR / temporary_filename

    saved_document_id = None
    stored_document = None

    try:
        # Step 1: Receive and temporarily save the upload.
        total_size = 0

        with temporary_path.open("wb") as destination:
            while True:
                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "File size exceeds the maximum allowed "
                            "limit of 10 MB."
                        ),
                    )

                destination.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        # Step 2: Validate the uploaded file.
        validate_file_content(temporary_path, extension)

        # Step 3: Save permanently and assign ownership.
        stored_document = document_storage_service.save_document(
            source_path=str(temporary_path),
            original_filename=file.filename,
            owner_id=current_user.user_id,
        )

        saved_document_id = stored_document["document_id"]

    except DocumentProcessingError as error:
        cleanup_stored_document(
            saved_document_id,
            current_user.user_id,
        )

        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except HTTPException:
        cleanup_stored_document(
            saved_document_id,
            current_user.user_id,
        )
        raise

    except Exception as error:
        cleanup_stored_document(
            saved_document_id,
            current_user.user_id,
        )

        logger.exception("Document upload failed.")

        raise HTTPException(
            status_code=500,
            detail=(
                "An unexpected error occurred while uploading "
                "the document."
            ),
        ) from error

    finally:
        # Remove only the temporary upload.
        temporary_path.unlink(missing_ok=True)
        await file.close()

    # Step 4: Submit document indexing to Celery.
    try:
        task_result = index_document_task.delay(saved_document_id)

    except Exception as error:
        logger.exception(
            "Could not queue indexing task for document %s",
            saved_document_id,
        )

        # Preserve the original document and metadata.
        # Its status remains "uploaded" so it can be retried later.
        raise HTTPException(
            status_code=503,
            detail=(
                "Document was uploaded, but background indexing "
                "could not be queued. Please retry indexing later. "
                f"Document ID: {saved_document_id}"
            ),
        ) from error

    # Step 5: Return immediately without waiting for indexing.
    return {
        "message": (
            "Document uploaded successfully. "
            "Indexing has been queued."
        ),
        "document_id": saved_document_id,
        "filename": stored_document["filename"],
        "file_type": stored_document["file_type"],
        "file_size": stored_document["file_size"],
        "status": "uploaded",
        "task_id": task_result.id,
    }
