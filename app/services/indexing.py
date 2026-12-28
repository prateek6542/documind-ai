
from app.services.document_processor import process_document
from app.services.chunking import create_document_chunks
from app.services.retrieval import embed_chunks
from app.services.vector_store import VectorStore


class DocumentIndexingService:
    """
    Coordinates document extraction, chunking,
    embedding generation, and vector storage.
    """

    def __init__(self, vector_store: VectorStore | None = None):
        self.vector_store = vector_store or VectorStore()

    def index_document(
        self,
        file_path: str,
        owner_id: str,
        document_id: str | None = None,
    ) -> dict:
        """
        Process a document and store its chunks in ChromaDB.

        Args:
            file_path: Path to the document.
            owner_id: ID of the user who owns the document.
            document_id: Optional existing document ID.

        Returns:
            Summary of the indexing operation.
        """

        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("A valid document owner is required.")

        if document_id is not None:
            if not isinstance(document_id, str):
                raise TypeError("Document ID must be a string.")

            if not document_id.strip():
                raise ValueError("Document ID cannot be empty.")

        # Step 1: Extract document content.
        document_data = process_document(file_path)

        # Step 2: Generate document chunks.
        if document_id is not None:
            chunks = create_document_chunks(
                document_data,
                document_id=document_id,
            )
        else:
            chunks = create_document_chunks(document_data)

        if not chunks:
            raise ValueError(
                "No text chunks were generated from the document."
            )

        # Step 3: Attach the authoritative document owner
        # to every chunk before generating embeddings.
        owned_chunks = []

        for chunk in chunks:
            owned_chunk = {
                **chunk,
                "owner_id": owner_id,
            }
            owned_chunks.append(owned_chunk)

        # Step 4: Generate embeddings.
        embedded_chunks = embed_chunks(owned_chunks)

        # Step 5: Store chunks and embeddings.
        stored_count = self.vector_store.add_chunks(
            embedded_chunks
        )

        # Step 6: Return indexing summary.
        return {
            "document_id": chunks[0]["document_id"],
            "owner_id": owner_id,
            "filename": document_data["filename"],
            "file_type": document_data["file_type"],
            "total_chunks": len(chunks),
            "stored_chunks": stored_count,
            "status": "indexed",
        }


# Reusable application-level service.
indexing_service = DocumentIndexingService()
