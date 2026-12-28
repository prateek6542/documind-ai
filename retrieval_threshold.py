
from app.database import SessionLocal
from app.models import Document
from app.services.search import SemanticSearchService
from app.services.vector_store import VectorStore


DOCUMENT_ID = "1ba96b650eff44eb85c337180b1ab8fe"


def get_document_owner(document_id):
    db = SessionLocal()

    try:
        document = (
            db.query(Document)
            .filter(Document.document_id == document_id)
            .first()
        )

        if document is None:
            raise ValueError(
                f"Document not found: {document_id}"
            )

        if not document.owner_id:
            raise ValueError(
                "Document has no assigned owner. "
                "Check the database ownership migration."
            )

        return document.owner_id

    finally:
        db.close()


def main():
    owner_id = get_document_owner(DOCUMENT_ID)

    service = SemanticSearchService(
        vector_store=VectorStore(),
        min_similarity_score=0.15,
    )

    results = service.search_documents(
        query="What was the total number of visitor visits?",
        owner_id=owner_id,
        top_k=5,
        document_id=DOCUMENT_ID,
    )

    print(f"\nResults returned: {len(results)}")

    for result in results:
        print("\nChunk:", result["chunk_id"])
        print("Similarity:", result["similarity_score"])
        print("Text:", result["text"])


if __name__ == "__main__":
    main()
