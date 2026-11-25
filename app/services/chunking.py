from uuid import uuid4

def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[str]:
    """
    Split document text into smaller overlapping chunks.

    Args:
        text: Original extracted document text.
        chunk_size: Maximum target size of each chunk.
        overlap: Number of overlapping characters.

    Returns:
        A list containing text chunks.
    """

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0:
        raise ValueError("Overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + chunk_size, text_length)

        # Prefer breaking at a word boundary.
        if end < text_length:
            boundary = text.rfind(" ", start, end)

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        # Move forward while retaining overlapping content.
        start = max(start + 1, end - overlap)

        # Avoid starting with whitespace.
        while start < text_length and text[start].isspace():
            start += 1

    return chunks

def create_document_chunks(
    document_data: dict,
    document_id: str | None = None,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[dict]:
    """
    Convert extracted document data into metadata-aware chunks.

    Each chunk contains document information, its position,
    optional page number, and the actual text.
    """

    if not isinstance(document_data, dict):
        raise TypeError("Document data must be a dictionary.")

    filename = document_data.get("filename")
    file_type = document_data.get("file_type")
    full_text = document_data.get("full_text", "")

    if not filename:
        raise ValueError("Document filename is required.")

    if not file_type:
        raise ValueError("Document file type is required.")

    if not isinstance(full_text, str):
        raise TypeError("Document full_text must be a string.")

    # Generate a unique ID if one was not supplied.
    if document_id is None:
        document_id = str(uuid4())

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("Document ID must be a non-empty string.")

    chunks = []
    chunk_index = 0

    # PDF extractors provide page-level text.
    extracted_pages = document_data.get("extracted_pages") or []

    if extracted_pages:
        for page in extracted_pages:

            page_number = page.get("page_number")
            page_text = page.get("text", "")

            if not isinstance(page_text, str):
                raise TypeError("Page text must be a string.")

            page_chunks = chunk_text(
                page_text,
                chunk_size=chunk_size,
                overlap=overlap,
            )

            for chunk in page_chunks:
                chunks.append({
                    "document_id": document_id,
                    "filename": filename,
                    "file_type": file_type,
                    "chunk_index": chunk_index,
                    "page_number": page_number,
                    "text": chunk,
                })

                chunk_index += 1

    else:
        # DOCX and TXT currently provide full text
        # without page-level information.
        text_chunks = chunk_text(
            full_text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for chunk in text_chunks:
            chunks.append({
                "document_id": document_id,
                "filename": filename,
                "file_type": file_type,
                "chunk_index": chunk_index,
                "page_number": None,
                "text": chunk,
            })

            chunk_index += 1

    return chunks
