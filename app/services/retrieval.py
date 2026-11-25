
from app.services.embedding import embedding_service
from app.services.similarity import rank_chunks


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Generate and attach embeddings to document chunks.

    This should be performed when documents are indexed,
    not every time a user asks a question.
    """

    if not isinstance(chunks, list):
        raise TypeError("Chunks must be a list.")

    if not chunks:
        return []

    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise TypeError("Every chunk must be a dictionary.")

        if not isinstance(chunk.get("text"), str):
            raise ValueError("Every chunk must contain text.")

        if not chunk["text"].strip():
            raise ValueError("Chunk text cannot be empty.")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_service.generate_embeddings(texts)

    if len(embeddings) != len(chunks):
        raise ValueError("Embedding count does not match chunk count.")

    embedded_chunks = []

    for chunk, embedding in zip(chunks, embeddings):
        embedded_chunks.append({
            **chunk,
            "embedding": embedding,
        })

    return embedded_chunks


def search_chunks(
    query: str,
    embedded_chunks: list[dict],
    top_k: int = 3,
) -> list[dict]:
    """
    Search document chunks using semantic similarity.
    """

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if not isinstance(embedded_chunks, list):
        raise TypeError("Embedded chunks must be a list.")

    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError("top_k must be an integer.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if not embedded_chunks:
        return []

    # Generate embedding for the user's question.
    query_embedding = embedding_service.generate_embedding(query)

    # Compare question against document chunk embeddings.
    results = rank_chunks(
        query_embedding=query_embedding,
        chunks=embedded_chunks,
        top_k=top_k,
    )

    return results
