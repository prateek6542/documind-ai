
"""
One-time migration to add owner_id metadata to existing ChromaDB chunks.

Default behaviour is DRY RUN.
Use --apply to write the ownership metadata.

This script:
1. Reads existing ChromaDB chunk IDs and metadata.
2. Retrieves document ownership from PostgreSQL.
3. Validates every chunk before making changes.
4. Adds owner_id without modifying IDs, text or embeddings.
5. Verifies the updated metadata after applying.
"""

import argparse
import sys
from collections import Counter

from app.database import SessionLocal
from app.models import Document
from app.services.vector_store import VectorStore


def load_document_owners(document_ids):
    """Retrieve document-to-owner mappings from PostgreSQL."""

    db = SessionLocal()

    try:
        documents = (
            db.query(Document.document_id, Document.owner_id)
            .filter(Document.document_id.in_(document_ids))
            .all()
        )

        return {
            document_id: owner_id
            for document_id, owner_id in documents
        }

    finally:
        db.close()


def inspect_chunks(collection):
    """
    Read all ChromaDB chunk IDs and metadata.

    No documents or embeddings are requested or modified.
    """

    result = collection.get(
        include=["metadatas"],
    )

    chunk_ids = result.get("ids") or []
    metadatas = result.get("metadatas") or []

    if len(chunk_ids) != len(metadatas):
        raise RuntimeError(
            "ChromaDB returned mismatched chunk IDs and metadata."
        )

    if len(set(chunk_ids)) != len(chunk_ids):
        raise RuntimeError(
            "Duplicate chunk IDs were returned by ChromaDB."
        )

    return chunk_ids, metadatas


def prepare_migration(chunk_ids, metadatas):
    """
    Validate all existing chunks and prepare updated metadata.

    No writes occur in this function.
    """

    document_ids = set()

    for chunk_id, metadata in zip(chunk_ids, metadatas):

        if not isinstance(metadata, dict):
            raise RuntimeError(
                f"Invalid metadata for chunk: {chunk_id}"
            )

        document_id = metadata.get("document_id")

        if (
            not isinstance(document_id, str)
            or not document_id.strip()
        ):
            raise RuntimeError(
                f"Missing or invalid document_id in chunk: {chunk_id}"
            )

        document_ids.add(document_id)

    if not document_ids:
        return [], [], Counter(), 0

    # Fetch ownership mappings from PostgreSQL.
    ownership_map = load_document_owners(document_ids)

    missing_documents = document_ids - set(ownership_map)

    if missing_documents:
        raise RuntimeError(
            "Some ChromaDB documents do not exist in PostgreSQL: "
            + ", ".join(sorted(missing_documents))
        )

    updated_ids = []
    updated_metadatas = []

    owner_counts = Counter()
    already_owned = 0

    for chunk_id, metadata in zip(chunk_ids, metadatas):

        document_id = metadata["document_id"]
        owner_id = ownership_map[document_id]

        if (
            not isinstance(owner_id, str)
            or not owner_id.strip()
        ):
            raise RuntimeError(
                f"Document {document_id} has no valid owner_id "
                "in PostgreSQL. Migration aborted."
            )

        existing_owner_id = metadata.get("owner_id")

        # Never silently overwrite conflicting ownership.
        if existing_owner_id is not None:

            if existing_owner_id != owner_id:
                raise RuntimeError(
                    f"Ownership mismatch for chunk {chunk_id}. "
                    "Existing ChromaDB owner_id does not match "
                    "PostgreSQL. Migration aborted."
                )

            already_owned += 1
            owner_counts[owner_id] += 1
            continue

        # Preserve every existing metadata field.
        updated_metadata = dict(metadata)
        updated_metadata["owner_id"] = owner_id

        updated_ids.append(chunk_id)
        updated_metadatas.append(updated_metadata)

        owner_counts[owner_id] += 1

    return (
        updated_ids,
        updated_metadatas,
        owner_counts,
        already_owned,
    )


def verify_migration(collection, expected_owner_map):
    """Verify every chunk has the expected PostgreSQL owner."""

    result = collection.get(
        include=["metadatas"],
    )

    chunk_ids = result.get("ids") or []
    metadatas = result.get("metadatas") or []

    if len(chunk_ids) != len(metadatas):
        raise RuntimeError(
            "Verification failed: mismatched IDs and metadata."
        )

    verified = 0

    for chunk_id, metadata in zip(chunk_ids, metadatas):

        if not isinstance(metadata, dict):
            raise RuntimeError(
                f"Verification failed: invalid metadata for {chunk_id}"
            )

        document_id = metadata.get("document_id")

        if document_id not in expected_owner_map:
            raise RuntimeError(
                f"Verification failed: unknown document ID "
                f"for chunk {chunk_id}"
            )

        expected_owner = expected_owner_map[document_id]
        actual_owner = metadata.get("owner_id")

        if actual_owner != expected_owner:
            raise RuntimeError(
                f"Verification failed for chunk {chunk_id}: "
                "owner_id does not match PostgreSQL."
            )

        verified += 1

    return verified


def main():
    parser = argparse.ArgumentParser(
        description="Migrate existing ChromaDB chunks to owner-aware metadata."
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply the migration. Without this flag, only a dry run is performed.",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("DOCUMIND AI - CHROMADB OWNERSHIP MIGRATION")
    print("=" * 65)

    if args.apply:
        print("MODE: APPLY")
    else:
        print("MODE: DRY RUN")

    print("\nConnecting to ChromaDB...")

    vector_store = VectorStore()

    collection = vector_store.collection

    initial_count = collection.count()

    print(f"Existing chunks: {initial_count}")

    if initial_count == 0:
        print("\nNo chunks found. Nothing to migrate.")
        return

    print("\nInspecting existing chunk metadata...")

    chunk_ids, metadatas = inspect_chunks(collection)

    if len(chunk_ids) != initial_count:
        raise RuntimeError(
            "Chunk count changed during inspection. "
            "Stop and investigate before migration."
        )

    (
        updated_ids,
        updated_metadatas,
        owner_counts,
        already_owned,
    ) = prepare_migration(chunk_ids, metadatas)

    print("\nMigration analysis:")
    print(f"Total chunks: {len(chunk_ids)}")
    print(f"Chunks requiring owner_id: {len(updated_ids)}")
    print(f"Chunks already correctly owned: {already_owned}")

    print("\nChunk distribution by owner:")

    for owner_id, count in sorted(owner_counts.items()):
        print(f"Owner {owner_id}: {count} chunks")

    if not args.apply:

        print("\nDRY RUN COMPLETE.")
        print("No ChromaDB records were modified.")
        print("\nReview the ownership distribution before applying.")

        return

    if not updated_ids:

        print("\nAll chunks already have correct ownership.")
        print("No changes are required.")

    else:

        print(
            f"\nApplying owner_id metadata to {len(updated_ids)} chunks..."
        )

        # Update metadata only.
        # Existing IDs, documents and embeddings are untouched.
        collection.update(
            ids=updated_ids,
            metadatas=updated_metadatas,
        )

    # Verify every chunk against PostgreSQL.
    document_ids = {
        metadata["document_id"]
        for metadata in metadatas
    }

    expected_owner_map = load_document_owners(document_ids)

    verified_count = verify_migration(
        collection,
        expected_owner_map,
    )

    final_count = collection.count()

    if final_count != initial_count:
        raise RuntimeError(
            "Verification failed: ChromaDB chunk count changed."
        )

    if verified_count != initial_count:
        raise RuntimeError(
            "Verification failed: not all chunks were verified."
        )

    print("\n" + "=" * 65)
    print("MIGRATION VERIFICATION SUCCESSFUL")
    print("=" * 65)

    print(f"Original chunk count: {initial_count}")
    print(f"Final chunk count: {final_count}")
    print(f"Verified owned chunks: {verified_count}")

    if args.apply:
        print("\nOwnership migration applied successfully.")
    else:
        print("\nDry-run verification completed.")

    print("=" * 65)


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:
        print("\nMIGRATION FAILED")
        print(f"Reason: {exc}")
        sys.exit(1)
