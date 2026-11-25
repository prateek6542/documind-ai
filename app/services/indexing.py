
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

    def index_document(self, file_path: str) -> dict:
        """
        Process a document and store its chunks in ChromaDB.

        Args:
            file_path: Path to the document.

        Returns:
            Summary of the indexing operation.
        """

        # Step 1: Extract document content.
        document_data = process_document(file_path)

        # Step 2: Generate metadata-aware chunks.
        chunks = create_document_chunks(document_data)

        if not chunks:
            raise ValueError(
                "No text chunks were generated from the document."
            )

        # Step 3: Generate embeddings.
        embedded_chunks = embed_chunks(chunks)

        # Step 4: Store chunks and embeddings.
        stored_count = self.vector_store.add_chunks(
            embedded_chunks
        )

        # Step 5: Return indexing summary.
        return {
            "document_id": chunks[0]["document_id"],
            "filename": document_data["filename"],
            "file_type": document_data["file_type"],
            "total_chunks": len(chunks),
            "stored_chunks": stored_count,
            "status": "indexed",
        }


# Reusable service instance.
indexing_service = DocumentIndexingService()
