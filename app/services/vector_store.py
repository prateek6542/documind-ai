
import math

import chromadb


class VectorStore:
    """
    Manage document embeddings through a centralized ChromaDB server.

    FastAPI and Celery connect to the same ChromaDB server.

    Searches use exact cosine similarity over all chunks matching
    the authenticated owner and optional document filter.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8001,
        collection_name: str = "documind_documents",
    ):
        if not isinstance(host, str) or not host.strip():
            raise ValueError("ChromaDB host must be provided.")

        if (
            not isinstance(port, int)
            or isinstance(port, bool)
            or not 1 <= port <= 65535
        ):
            raise ValueError("Invalid ChromaDB server port.")

        self.host = host
        self.port = port

        self.client = chromadb.HttpClient(
            host=self.host,
            port=self.port,
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": "cosine",
                "description": "DocuMind AI document embeddings",
            },
        )

    @staticmethod
    def _validate_owner_id(owner_id: str) -> None:
        """Validate the user ID used for ownership filtering."""

        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError(
                "A valid document owner is required."
            )

    @staticmethod
    def _cosine_similarity(
        query_embedding: list[float],
        stored_embedding,
    ) -> float:
        """Calculate exact cosine similarity between two embeddings."""

        query = [float(value) for value in query_embedding]
        stored = [float(value) for value in stored_embedding]

        if len(query) != len(stored):
            raise ValueError(
                "Query and stored embedding dimensions do not match."
            )

        dot_product = sum(
            left * right
            for left, right in zip(query, stored)
        )

        query_norm = math.sqrt(sum(value * value for value in query))
        stored_norm = math.sqrt(sum(value * value for value in stored))

        if query_norm == 0 or stored_norm == 0:
            return 0.0

        similarity = dot_product / (query_norm * stored_norm)

        # Protect against tiny floating-point rounding differences.
        return max(-1.0, min(1.0, similarity))

    def add_chunks(self, chunks: list[dict]) -> int:
        """Store document chunks and their embeddings."""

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
                raise TypeError(
                    "Every chunk must be a dictionary."
                )

            required_fields = [
                "document_id",
                "owner_id",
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
            owner_id = chunk["owner_id"]
            chunk_index = chunk["chunk_index"]

            if (
                not isinstance(document_id, str)
                or not document_id.strip()
            ):
                raise ValueError(
                    "Document ID must be a non-empty string."
                )

            self._validate_owner_id(owner_id)

            if (
                not isinstance(chunk_index, int)
                or isinstance(chunk_index, bool)
                or chunk_index < 0
            ):
                raise ValueError(
                    "Chunk index must be a non-negative integer."
                )

            if (
                not isinstance(chunk["text"], str)
                or not chunk["text"].strip()
            ):
                raise ValueError("Chunk text cannot be empty.")

            if (
                not isinstance(chunk["filename"], str)
                or not chunk["filename"].strip()
            ):
                raise ValueError(
                    "Filename must be a non-empty string."
                )

            if (
                not isinstance(chunk["file_type"], str)
                or not chunk["file_type"].strip()
            ):
                raise ValueError(
                    "File type must be a non-empty string."
                )

            embedding = chunk["embedding"]

            if not isinstance(embedding, list) or not embedding:
                raise ValueError(
                    "Embedding must be a non-empty list."
                )

            if any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                for value in embedding
            ):
                raise ValueError(
                    "Embedding must contain finite numeric values."
                )

            chunk_id = f"{document_id}_{chunk_index}"

            metadata = {
                "document_id": document_id,
                "owner_id": owner_id,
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
        owner_id: str,
        top_k: int = 3,
        document_id: str | None = None,
    ) -> list[dict]:
        """
        Search all matching chunks using exact cosine similarity.

        Retrieval is restricted to the supplied owner and,
        optionally, a specific document.
        """

        if (
            not isinstance(query_embedding, list)
            or not query_embedding
        ):
            raise ValueError(
                "Query embedding cannot be empty."
            )

        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            for value in query_embedding
        ):
            raise ValueError(
                "Query embedding must contain finite numeric values."
            )

        self._validate_owner_id(owner_id)

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
        ):
            raise TypeError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        where = {"owner_id": owner_id}

        if document_id is not None:
            if (
                not isinstance(document_id, str)
                or not document_id.strip()
            ):
                raise ValueError(
                    "Document ID must be a non-empty string."
                )

            where = {
                "$and": [
                    {"owner_id": owner_id},
                    {"document_id": document_id},
                ]
            }

        # Retrieve every chunk matching the ownership filters.
        # Unlike approximate vector search, this does not depend
        # on the HNSW index to find the nearest neighbours.
        results = self.collection.get(
            where=where,
            include=[
                "documents",
                "metadatas",
                "embeddings",
            ],
        )

        result_ids = results.get("ids") or []
        result_documents = results.get("documents") or []
        result_metadatas = results.get("metadatas") or []
        result_embeddings = results.get("embeddings")

        if not result_ids:
            return []

        if result_embeddings is None:
            raise RuntimeError(
                "ChromaDB did not return stored embeddings."
            )

        matches = []

        for index, chunk_id in enumerate(result_ids):
            similarity_score = self._cosine_similarity(
                query_embedding,
                result_embeddings[index],
            )

            matches.append({
                "chunk_id": chunk_id,
                "text": result_documents[index],
                "metadata": result_metadatas[index],
                "similarity_score": similarity_score,
            })

        matches.sort(
            key=lambda item: item["similarity_score"],
            reverse=True,
        )

        return matches[:top_k]

    def delete_document(self, document_id: str) -> None:
        """Delete all chunks belonging to a document."""

        if (
            not isinstance(document_id, str)
            or not document_id.strip()
        ):
            raise ValueError(
                "Document ID must be a non-empty string."
            )

        self.collection.delete(
            where={"document_id": document_id}
        )

    def count(self) -> int:
        """Return total number of stored chunks."""

        return self.collection.count()
