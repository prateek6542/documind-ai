
import re
from pathlib import Path

import pymupdf
from docx import Document


class DocumentProcessingError(Exception):
    """Raised when a document cannot be processed."""


# Indian currency amounts, such as:
# ₹6,00,000
# ₹5,64,000
# ₹36,000
CORRUPTED_RUPEE_AMOUNT_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])I(?=\s*\d{1,3}(?:,\d{2})*,\d{3}\b)"
)

FINANCIAL_CONTEXT_PATTERN = re.compile(
    r"\b("
    r"budget|expenditure|unspent|staff costs|"
    r"purchases|utilities|events cost|allocated|"
    r"amount|expenses|fees|revenue|price|cost|"
    r"financial"
    r")\b",
    re.IGNORECASE,
)


def normalize_pdf_currency_text(text: str) -> str:
    """
    Correct a known PDF extraction issue where the rupee
    symbol is extracted as a capital letter I.

    The correction is restricted to paragraphs containing
    financial terminology and Indian-formatted amounts.

    Ordinary occurrences of the letter I are preserved.
    """

    if not isinstance(text, str):
        raise TypeError("PDF text must be a string.")

    paragraphs = re.split(r"(\n\s*\n)", text)
    normalized_paragraphs = []

    for paragraph in paragraphs:
        if FINANCIAL_CONTEXT_PATTERN.search(paragraph):
            paragraph = CORRUPTED_RUPEE_AMOUNT_PATTERN.sub(
                "₹",
                paragraph,
            )

        normalized_paragraphs.append(paragraph)

    return "".join(normalized_paragraphs)


def extract_pdf(file_path: str) -> dict:
    """
    Extract text from a PDF while preserving page numbers.
    """

    path = Path(file_path)

    if not path.exists():
        raise DocumentProcessingError("PDF file does not exist.")

    if path.suffix.lower() != ".pdf":
        raise DocumentProcessingError("Only PDF files are supported.")

    try:
        with pymupdf.open(path) as pdf:
            if pdf.is_encrypted:
                raise DocumentProcessingError(
                    "Password-protected PDFs are not supported."
                )

            if pdf.page_count == 0:
                raise DocumentProcessingError(
                    "PDF contains no pages."
                )

            pages = []

            for page_number, page in enumerate(pdf, start=1):
                extracted_text = page.get_text("text").strip()

                text = normalize_pdf_currency_text(
                    extracted_text
                )

                pages.append({
                    "page_number": page_number,
                    "text": text,
                })

            full_text = "\n\n".join(
                page["text"]
                for page in pages
                if page["text"]
            )

            if not full_text:
                raise DocumentProcessingError(
                    "No extractable text found in this PDF."
                )

            return {
                "filename": path.name,
                "file_type": "pdf",
                "total_pages": pdf.page_count,
                "extracted_pages": pages,
                "full_text": full_text,
            }

    except DocumentProcessingError:
        raise

    except Exception as exc:
        raise DocumentProcessingError(
            f"Failed to process PDF: {exc}"
        ) from exc


def extract_docx(file_path: str) -> dict:
    """
    Extract paragraphs and tables from a DOCX document.
    """

    path = Path(file_path)

    if not path.exists():
        raise DocumentProcessingError("DOCX file does not exist.")

    if path.suffix.lower() != ".docx":
        raise DocumentProcessingError(
            "Only DOCX files are supported."
        )

    try:
        document = Document(path)

        sections = []

        for paragraph in document.paragraphs:
            text = paragraph.text.strip()

            if text:
                sections.append(text)

        for table in document.tables:
            for row in table.rows:
                row_text = [
                    cell.text.strip()
                    for cell in row.cells
                ]

                cleaned_row = " | ".join(
                    value
                    for value in row_text
                    if value
                )

                if cleaned_row:
                    sections.append(cleaned_row)

        full_text = "\n\n".join(sections)

        if not full_text:
            raise DocumentProcessingError(
                "No extractable text found in this DOCX."
            )

        return {
            "filename": path.name,
            "file_type": "docx",
            "total_pages": None,
            "extracted_pages": [],
            "full_text": full_text,
        }

    except DocumentProcessingError:
        raise

    except Exception as exc:
        raise DocumentProcessingError(
            f"Failed to process DOCX: {exc}"
        ) from exc


def extract_txt(file_path: str) -> dict:
    """
    Extract text from a plain-text file.
    """

    path = Path(file_path)

    if not path.exists():
        raise DocumentProcessingError("TXT file does not exist.")

    if path.suffix.lower() != ".txt":
        raise DocumentProcessingError(
            "Only TXT files are supported."
        )

    try:
        full_text = path.read_text(
            encoding="utf-8-sig"
        ).strip()

        if not full_text:
            raise DocumentProcessingError(
                "TXT file is empty."
            )

        return {
            "filename": path.name,
            "file_type": "txt",
            "total_pages": None,
            "extracted_pages": [],
            "full_text": full_text,
        }

    except DocumentProcessingError:
        raise

    except UnicodeDecodeError as exc:
        raise DocumentProcessingError(
            "TXT file must use UTF-8 encoding."
        ) from exc

    except Exception as exc:
        raise DocumentProcessingError(
            f"Failed to process TXT: {exc}"
        ) from exc


def process_document(file_path: str) -> dict:
    """
    Automatically detect the document type and extract its content.
    """

    path = Path(file_path)

    if not path.exists():
        raise DocumentProcessingError(
            "Document file does not exist."
        )

    extension = path.suffix.lower()

    extractors = {
        ".pdf": extract_pdf,
        ".docx": extract_docx,
        ".txt": extract_txt,
    }

    extractor = extractors.get(extension)

    if extractor is None:
        raise DocumentProcessingError(
            f"Unsupported file format: {extension}. "
            "Supported formats are PDF, DOCX, and TXT."
        )

    return extractor(str(path))
