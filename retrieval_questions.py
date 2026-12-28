
from app.database import SessionLocal
from app.models import Document
from app.services.search import semantic_search_service


DOCUMENT_ID = "1ba96b650eff44eb85c337180b1ab8fe"

QUESTIONS = [
    "What was the total number of visitor visits?",
    "How many active members did the library have?",
    "What was the actual expenditure?",
    "How many people attended the Summer Reading Launch?",
    "When was the water leak repaired?",
    "Which company was selected for the digital catalogue?",
]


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

    for question in QUESTIONS:
        print("\n" + "=" * 70)
        print("QUESTION:", question)

        results = semantic_search_service.search_documents(
            query=question,
            owner_id=owner_id,
            top_k=3,
            document_id=DOCUMENT_ID,
        )

        print("RETRIEVED RESULTS:", len(results))

        for result in results:
            print("\nChunk:", result["chunk_id"])
            print(
                "Score:",
                round(result["similarity_score"], 4),
            )
            print("Text:", result["text"][:350])


if __name__ == "__main__":
    main()
