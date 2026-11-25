
from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingService:
    """
    Generate text embeddings using Sentence Transformers.
    """

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION = 384

    def __init__(self):
        """
        Load the embedding model.
        """
        self.model = SentenceTransformer(self.MODEL_NAME)

    def generate_embedding(self, text: str) -> list[float]:
        """
        Convert a single text into a numerical vector.
        """

        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        if not text.strip():
            raise ValueError("Input text cannot be empty.")

        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embedding.tolist()

    def generate_embeddings(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """
        Convert multiple text chunks into numerical vectors.
        """

        if not isinstance(texts, list):
            raise TypeError("Input must be a list of strings.")

        if not texts:
            return []

        if not all(
            isinstance(text, str) and text.strip()
            for text in texts
        ):
            raise ValueError(
                "Every input must be a non-empty string."
            )

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return embeddings.tolist()


# Create a reusable service instance.
embedding_service = EmbeddingService()
