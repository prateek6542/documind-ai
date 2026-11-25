
from app.services.embedding import embedding_service
from app.services.vector_store import VectorStore


class SemanticSearchService:
    """
    Search persistently stored document chunks
    using natural-language queries.
    """

    def __init__(
        self,
        vector_store: VectorStore | None = None,
        min_similarity_score: float = 0.25,
    ):
        if (
            not isinstance(min_similarity_score, (int, float))
            or isinstance(min_similarity_score, bool)
        ):
            raise TypeError(
                "Minimum similarity score must be a number."
            )

        if not 0 <= min_similarity_score <= 1:
            raise ValueError(
                "Minimum similarity score must be between 0 and 1."
            )

        self.vector_store = vector_store or VectorStore()
        self.min_similarity_score = min_similarity_score

    def search_documents(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[dict]:
        """
        Find relevant document chunks for a query.

        Results below the minimum similarity score
        are excluded.
        """

        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.vector_store.count() == 0:
            return []

        # Generate embedding for the user's question.
        query_embedding = embedding_service.generate_embedding(
            query.strip()
        )

        # Search the persistent vector database.
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        # Reject results below the configured threshold.
        filtered_results = [
            result
            for result in results
            if result["similarity_score"] >= self.min_similarity_score
        ]

        return filtered_results


# Reusable application-level service.
semantic_search_service = SemanticSearchService()
