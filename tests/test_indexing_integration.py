
from app.services.indexing import DocumentIndexingService
from app.services.vector_store import VectorStore


TEST_OWNER_ID = "test-owner-123"


def test_real_document_indexing_and_storage(tmp_path):
    # Create a real sample document.
    document_path = tmp_path / "sample.txt"

    document_path.write_text(
        """
        DocuMind AI is an intelligent document research assistant.

        It extracts text from documents, divides the content into
        smaller chunks, and generates embeddings.

        These embeddings are stored in a vector database.
        Semantic search retrieves relevant information based
        on the meaning of a user's query.
        """,
        encoding="utf-8",
    )

    # Use an isolated ChromaDB database.
    vector_store = VectorStore(
        database_path=str(tmp_path / "integration_chroma"),
        collection_name="integration_test",
    )

    indexing_service = DocumentIndexingService(
        vector_store=vector_store
    )

    # Index the actual document with its owner ID.
    result = indexing_service.index_document(
        file_path=str(document_path),
        owner_id=TEST_OWNER_ID,
    )

    # Verify indexing results.
    assert result["filename"] == "sample.txt"
    assert result["file_type"] == "txt"
    assert result["status"] == "indexed"
    assert result["total_chunks"] > 0
    assert result["stored_chunks"] == result["total_chunks"]
    assert result["owner_id"] == TEST_OWNER_ID

    # Verify persistent vector storage.
    assert vector_store.count() == result["total_chunks"]

    # Search using a real generated query embedding.
    from app.services.embedding import embedding_service

    query_embedding = embedding_service.generate_embedding(
        "How does DocuMind AI retrieve relevant information?"
    )

    search_results = vector_store.search(
        query_embedding=query_embedding,
        owner_id=TEST_OWNER_ID,
        top_k=3,
    )

    assert len(search_results) > 0
    assert all(
        "text" in item and "metadata" in item
        for item in search_results
    )

    # Verify that retrieved chunks belong to the expected owner.
    assert all(
        item["metadata"]["owner_id"] == TEST_OWNER_ID
        for item in search_results
    )

    assert any(
        "semantic search" in item["text"].lower()
        or "vector database" in item["text"].lower()
        for item in search_results
    )
