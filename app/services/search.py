
import re
from typing import ClassVar

from app.services.embedding import embedding_service
from app.services.vector_store import VectorStore


class SemanticSearchService:
    """
    Search document chunks using hybrid semantic and
    keyword-based relevance ranking.

    Every search is scoped to the requesting user's documents.
    """

    STOP_WORDS: ClassVar[set[str]] = {
        "a", "an", "and", "are", "as", "at", "be", "by",
        "can", "could", "did", "do", "does", "for", "from",
        "had", "has", "have", "how", "i", "in", "into",
        "is", "it", "me", "my", "of", "on", "or", "our",
        "please", "the", "their", "them", "there", "these",
        "they", "this", "those", "to", "was", "we", "were",
        "what", "when", "where", "which", "who", "why",
        "with", "would", "you", "your",
    }

    # Keep the semantic threshold as a safety check.
    # Strong keyword matches can also qualify a result.
    KEYWORD_MATCH_THRESHOLD = 0.40

    # Combined score:
    # 65% semantic similarity + 35% keyword relevance.
    SEMANTIC_WEIGHT = 0.65
    KEYWORD_WEIGHT = 0.35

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

    @staticmethod
    def validate_owner_id(owner_id: str) -> None:
        """Ensure every search has a valid authenticated owner ID."""

        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError(
                "A valid document owner is required for search."
            )

    @staticmethod
    def normalize_token(token: str) -> str:
        """
        Normalize common plural word forms.

        Examples:
            visits -> visit
            visitors -> visitor
            policies -> policy
        """

        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"

        if (
            len(token) > 4
            and token.endswith("s")
            and not token.endswith("ss")
        ):
            return token[:-1]

        return token

    @classmethod
    def tokenize(cls, text: str) -> set[str]:
        """Convert text into normalized meaningful tokens."""

        tokens = re.findall(r"[a-z0-9]+", text.lower())

        return {
            cls.normalize_token(token)
            for token in tokens
            if token not in cls.STOP_WORDS
        }

    @classmethod
    def calculate_keyword_score(
        cls,
        query: str,
        document_text: str,
    ) -> float:
        """
        Calculate the proportion of meaningful query terms
        found in a document chunk.
        """

        query_tokens = cls.tokenize(query)

        if not query_tokens:
            return 0.0

        document_tokens = cls.tokenize(document_text)

        matching_tokens = query_tokens.intersection(
            document_tokens
        )

        return len(matching_tokens) / len(query_tokens)

    def search_documents(
        self,
        query: str,
        owner_id: str,
        top_k: int = 3,
        document_id: str | None = None,
    ) -> list[dict]:
        """
        Find relevant document chunks using hybrid retrieval.

        Retrieval is always restricted to owner_id.

        If document_id is supplied, retrieval is restricted
        to that document belonging to the specified owner.
        """

        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        self.validate_owner_id(owner_id)

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if document_id is not None:
            if not isinstance(document_id, str):
                raise TypeError(
                    "Document ID must be a non-empty string."
                )

            if not document_id.strip():
                raise ValueError(
                    "Document ID must be a non-empty string."
                )

        # Avoid unnecessary embedding generation for an empty database.
        if self.vector_store.count() == 0:
            return []

        normalized_query = query.strip()

        # Retrieve more candidates than the final requested count.
        candidate_k = max(top_k * 10, 50)

        query_embedding = embedding_service.generate_embedding(
            normalized_query
        )

        # ChromaDB applies ownership filtering before returning results.
        results = self.vector_store.search(
            query_embedding=query_embedding,
            owner_id=owner_id,
            top_k=candidate_k,
            document_id=document_id,
        )

        ranked_results = []

        for result in results:
            similarity_score = result["similarity_score"]

            keyword_score = self.calculate_keyword_score(
                normalized_query,
                result["text"],
            )

            # Keep results that have either:
            # 1. Sufficient semantic similarity, or
            # 2. A strong keyword match.
            if (
                similarity_score < self.min_similarity_score
                and keyword_score < self.KEYWORD_MATCH_THRESHOLD
            ):
                continue

            combined_score = (
                self.SEMANTIC_WEIGHT * similarity_score
                + self.KEYWORD_WEIGHT * keyword_score
            )

            ranked_results.append(
                (combined_score, result)
            )

        # Highest combined relevance score first.
        ranked_results.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        return [
            result
            for _, result in ranked_results[:top_k]
        ]


# Reusable application-level service.
semantic_search_service = SemanticSearchService()
