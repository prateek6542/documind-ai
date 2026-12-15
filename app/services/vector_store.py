
from pathlib import Path

import chromadb


class VectorStore:
    """
    Manage persistent document embeddings using ChromaDB.
    """

    def __init__(
        self,
        database_path: str = "./chroma_data",
        collection_name: str = "documind_documents",
    ):
        self.database_path = Path(database_path)
        self.database_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.client = chromadb.PersistentClient(
            path=str(self.database_path)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": "cosine",
                "description": "DocuMind AI document embeddings",
            },
        )

    def add_chunks(self, chunks: list[dict]) -> int:
        """
        Store document chunks and their embeddings.
        """

        if not isinstance(chunks, list):
            raise TypeError("Chunks must be a list.")

        if not chunks:
            return 0

        ids = []
        documents = []
        embeddings = []
        metadatas = []

        for chunk in chunks:

            if not isinstance(chunk, dict):
                raise TypeError("Every chunk must be a dictionary.")

            required_fields = [
                "document_id",
                "filename",
                "file_type",
                "chunk_index",
                "text",
                "embedding",
            ]

            for field in required_fields:
                if field not in chunk:
                    raise ValueError(
                        f"Missing required chunk field: {field}"
                    )

            document_id = chunk["document_id"]
            chunk_index = chunk["chunk_index"]

            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError("Document ID must be a non-empty string.")

            if (
                not isinstance(chunk_index, int)
                or isinstance(chunk_index, bool)
                or chunk_index < 0
            ):
                raise ValueError(
                    "Chunk index must be a non-negative integer."
                )

            if not isinstance(chunk["text"], str) or not chunk["text"].strip():
                raise ValueError("Chunk text cannot be empty.")

            embedding = chunk["embedding"]

            if not isinstance(embedding, list) or not embedding:
                raise ValueError("Embedding must be a non-empty list.")

            chunk_id = f"{document_id}_{chunk_index}"

            metadata = {
                "document_id": document_id,
                "filename": chunk["filename"],
                "file_type": chunk["file_type"],
                "chunk_index": chunk_index,
            }

            if chunk.get("page_number") is not None:
                metadata["page_number"] = chunk["page_number"]

            ids.append(chunk_id)
            documents.append(chunk["text"])
            embeddings.append(embedding)
            metadatas.append(metadata)

        # Add or update records using stable IDs.
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        return len(ids)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 3,
        document_id: str | None = None,
    ) -> list[dict]:
        """
        Search stored chunks using an embedding vector.

        When document_id is supplied, only chunks belonging
        to that document are searched.
        """

        if not isinstance(query_embedding, list) or not query_embedding:
            raise ValueError("Query embedding cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        where = None

        if document_id is not None:
            if not isinstance(document_id, str):
                raise TypeError(
                    "Document ID must be a non-empty string."
                )

            if not document_id.strip():
                raise ValueError(
                    "Document ID must be a non-empty string."
                )

            where = {"document_id": document_id}

        # Check whether the entire collection is empty.
        if self.collection.count() == 0:
            return []

        # Apply document filtering directly in ChromaDB query.
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        matches = []

        for index in range(len(results["ids"][0])):

            distance = results["distances"][0][index]

            matches.append({
                "chunk_id": results["ids"][0][index],
                "text": results["documents"][0][index],
                "metadata": results["metadatas"][0][index],
                "similarity_score": 1.0 - distance,
            })

        return matches

    def delete_document(self, document_id: str) -> None:
        """
        Delete all chunks belonging to a document.
        """

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Document ID must be a non-empty string.")

        self.collection.delete(
            where={"document_id": document_id}
        )

    def count(self) -> int:
        """
        Return total number of stored chunks.
        """

        return self.collection.count()
