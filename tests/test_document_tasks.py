
from unittest.mock import Mock

import pytest

from app.tasks.document_tasks import index_document_task


@pytest.fixture
def mocked_task_services(monkeypatch):
    """Mock document storage and indexing services."""

    document_id = "test-document-123"
    owner_id = "test-owner-123"

    document = {
        "document_id": document_id,
        "filename": "test.pdf",
        "file_type": "pdf",
        "file_size": 5000,
        "file_path": "uploads/test-document-123.pdf",
        "status": "uploaded",
        "owner_id": owner_id,
    }

    indexing_result = {
        "document_id": document_id,
        "owner_id": owner_id,
        "filename": "test.pdf",
        "file_type": "pdf",
        "total_chunks": 5,
        "stored_chunks": 5,
        "status": "indexed",
    }

    get_document_internal_mock = Mock(return_value=document)
    update_status_mock = Mock(return_value=True)
    index_document_mock = Mock(return_value=indexing_result)
    vector_delete_mock = Mock()

    monkeypatch.setattr(
        "app.tasks.document_tasks.document_storage_service.get_document_internal",
        get_document_internal_mock,
    )

    monkeypatch.setattr(
        "app.tasks.document_tasks.document_storage_service.update_document_status",
        update_status_mock,
    )

    monkeypatch.setattr(
        "app.tasks.document_tasks.indexing_service.index_document",
        index_document_mock,
    )

    monkeypatch.setattr(
        "app.tasks.document_tasks.indexing_service.vector_store.delete_document",
        vector_delete_mock,
    )

    return {
        "document_id": document_id,
        "owner_id": owner_id,
        "document": document,
        "indexing_result": indexing_result,
        "get": get_document_internal_mock,
        "update_status": update_status_mock,
        "index": index_document_mock,
        "vector_delete": vector_delete_mock,
    }


# --------------------------------------------------
# Successful indexing tests
# --------------------------------------------------

def test_document_indexing_successfully(mocked_task_services):
    result = index_document_task.run(
        mocked_task_services["document_id"]
    )

    assert result["status"] == "indexed"
    assert result["total_chunks"] == 5
    assert result["stored_chunks"] == 5
    assert result["owner_id"] == mocked_task_services["owner_id"]

    mocked_task_services["get"].assert_called_once_with(
        mocked_task_services["document_id"]
    )

    mocked_task_services["index"].assert_called_once_with(
        file_path=mocked_task_services["document"]["file_path"],
        owner_id=mocked_task_services["owner_id"],
        document_id=mocked_task_services["document_id"],
    )

    calls = mocked_task_services["update_status"].call_args_list

    assert len(calls) == 2

    assert calls[0].args == (
        mocked_task_services["document_id"],
        "indexing",
    )

    assert calls[1].args == (
        mocked_task_services["document_id"],
        "indexed",
    )

    mocked_task_services["vector_delete"].assert_not_called()


# --------------------------------------------------
# Missing document tests
# --------------------------------------------------

def test_indexing_missing_document(monkeypatch):
    get_mock = Mock(return_value=None)
    update_mock = Mock()
    index_mock = Mock()

    monkeypatch.setattr(
        "app.tasks.document_tasks.document_storage_service.get_document_internal",
        get_mock,
    )

    monkeypatch.setattr(
        "app.tasks.document_tasks.document_storage_service.update_document_status",
        update_mock,
    )

    monkeypatch.setattr(
        "app.tasks.document_tasks.indexing_service.index_document",
        index_mock,
    )

    result = index_document_task.run("missing-document")

    assert result["status"] == "not_found"
    assert result["document_id"] == "missing-document"

    get_mock.assert_called_once_with("missing-document")
    update_mock.assert_not_called()
    index_mock.assert_not_called()


# --------------------------------------------------
# Already indexed document tests
# --------------------------------------------------

def test_already_indexed_document_is_skipped(
    mocked_task_services,
):
    mocked_task_services["document"]["status"] = "indexed"

    result = index_document_task.run(
        mocked_task_services["document_id"]
    )

    assert result["status"] == "indexed"
    assert result["message"] == "Document is already indexed."

    mocked_task_services["get"].assert_called_once_with(
        mocked_task_services["document_id"]
    )
    mocked_task_services["index"].assert_not_called()
    mocked_task_services["update_status"].assert_not_called()
    mocked_task_services["vector_delete"].assert_not_called()


# --------------------------------------------------
# Failed indexing tests
# --------------------------------------------------

def test_document_indexing_failure_marks_document_failed(
    mocked_task_services,
):
    mocked_task_services["index"].side_effect = RuntimeError(
        "Embedding generation failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding generation failed",
    ):
        index_document_task.run(
            mocked_task_services["document_id"]
        )

    calls = mocked_task_services["update_status"].call_args_list

    assert len(calls) == 2

    assert calls[0].args == (
        mocked_task_services["document_id"],
        "indexing",
    )

    assert calls[1].args == (
        mocked_task_services["document_id"],
        "failed",
    )

    mocked_task_services["vector_delete"].assert_called_once_with(
        mocked_task_services["document_id"]
    )


# --------------------------------------------------
# Partial vector cleanup failure test
# --------------------------------------------------

def test_indexing_failure_handles_vector_cleanup_error(
    mocked_task_services,
):
    mocked_task_services["index"].side_effect = RuntimeError(
        "Indexing failed"
    )

    mocked_task_services["vector_delete"].side_effect = RuntimeError(
        "ChromaDB unavailable"
    )

    with pytest.raises(RuntimeError, match="Indexing failed"):
        index_document_task.run(
            mocked_task_services["document_id"]
        )

    calls = mocked_task_services["update_status"].call_args_list

    assert calls[-1].args == (
        mocked_task_services["document_id"],
        "failed",
    )

    mocked_task_services["vector_delete"].assert_called_once_with(
        mocked_task_services["document_id"]
    )


# --------------------------------------------------
# Invalid ownership tests
# --------------------------------------------------

def test_document_without_owner_is_rejected(
    mocked_task_services,
):
    mocked_task_services["document"].pop("owner_id")

    with pytest.raises(
        ValueError,
        match="Document has no valid owner",
    ):
        index_document_task.run(
            mocked_task_services["document_id"]
        )

    mocked_task_services["index"].assert_not_called()
    mocked_task_services["vector_delete"].assert_called_once_with(
        mocked_task_services["document_id"]
    )

    calls = mocked_task_services["update_status"].call_args_list

    assert calls[-1].args == (
        mocked_task_services["document_id"],
        "failed",
    )
