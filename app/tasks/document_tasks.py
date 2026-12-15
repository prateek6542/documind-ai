
import logging

from app.celery_app import celery_app
from app.services.document_storage import document_storage_service
from app.services.indexing import indexing_service


logger = logging.getLogger(__name__)


@celery_app.task(
    bind=True,
    name="app.tasks.document_tasks.index_document",
)
def index_document_task(self, document_id: str) -> dict:
    """
    Index a previously uploaded document in the background.

    Workflow:
    1. Retrieve document metadata from PostgreSQL.
    2. Update status to indexing.
    3. Extract, chunk, embed and store document vectors.
    4. Update status to indexed.

    If indexing fails:
    - Remove any partially stored vectors.
    - Mark the document as failed.
    - Preserve the original document and metadata for investigation.
    """

    logger.info(
        "Starting background indexing for document %s",
        document_id,
    )

    # Step 1: Retrieve document metadata.
    document = document_storage_service.get_document(document_id)

    if document is None:
        logger.warning(
            "Document %s no longer exists. Skipping indexing.",
            document_id,
        )

        return {
            "document_id": document_id,
            "status": "not_found",
        }

    # Avoid unnecessarily indexing an already completed document.
    if document["status"] == "indexed":
        return {
            "document_id": document_id,
            "status": "indexed",
            "message": "Document is already indexed.",
        }

    try:
        # Step 2: Mark document as processing.
        updated = document_storage_service.update_document_status(
            document_id,
            "indexing",
        )

        if not updated:
            return {
                "document_id": document_id,
                "status": "not_found",
            }

        # Step 3: Run the existing RAG indexing pipeline.
        indexing_result = indexing_service.index_document(
            file_path=document["file_path"],
            document_id=document_id,
        )

        # Step 4: Mark document as successfully indexed.
        updated = document_storage_service.update_document_status(
            document_id,
            "indexed",
        )

        if not updated:
            # The document may have been deleted while indexing.
            indexing_service.vector_store.delete_document(document_id)

            return {
                "document_id": document_id,
                "status": "not_found",
            }

        logger.info(
            "Successfully indexed document %s. Total chunks: %s",
            document_id,
            indexing_result["total_chunks"],
        )

        return indexing_result

    except Exception:
        logger.exception(
            "Background indexing failed for document %s",
            document_id,
        )

        # Remove partially indexed vectors.
        try:
            indexing_service.vector_store.delete_document(document_id)

        except Exception:
            logger.exception(
                "Could not clean up vectors for document %s",
                document_id,
            )

        # Preserve the document and mark it as failed.
        try:
            document_storage_service.update_document_status(
                document_id,
                "failed",
            )

        except Exception:
            logger.exception(
                "Could not update failed status for document %s",
                document_id,
            )

        raise
