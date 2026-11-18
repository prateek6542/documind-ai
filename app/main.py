
import zipfile
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.services.document_processor import (
    DocumentProcessingError,
    process_document,
)

app = FastAPI(
    title="DocuMind AI",
    description="An intelligent document research assistant.",
    version="0.1.0",
)

# Upload configuration
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
CHUNK_SIZE = 1024 * 1024  # 1 MB


def validate_file_content(file_path: Path, extension: str):
    """
    Validate the actual content of an uploaded file.
    """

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

                # Check archive integrity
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


@app.get("/")
def home():
    return {"message": "Welcome to DocuMind AI"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/documents/upload")
async def upload_document(file: Annotated[UploadFile, File(...)]):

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

    unique_filename = f"{uuid4().hex}{extension}"
    file_path = UPLOAD_DIR / unique_filename

    try:
        # Read and save file in chunks
        total_size = 0

        with file_path.open("wb") as destination:

            while True:
                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File size exceeds the maximum allowed limit of 10 MB.",
                    )

                destination.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        # Validate actual file content
        validate_file_content(file_path, extension)

        # Extract document content
        result = process_document(str(file_path))

        return {
            "message": "Document uploaded and processed successfully.",
            "original_filename": file.filename,
            "stored_filename": unique_filename,
            "file_type": result["file_type"],
            "total_pages": result["total_pages"],
            "extracted_text": result["full_text"],
        }

    except DocumentProcessingError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing the document.",
        ) from error

    finally:
        # Remove unsuccessful uploads
        if file_path.exists():
            file_path.unlink(missing_ok=True)

        await file.close()
