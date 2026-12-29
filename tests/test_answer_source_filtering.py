
from app.services.answer_generation import AnswerGenerationService


def make_chunk(text, chunk_index, page_number=1, document_id="doc-1"):
    return {
        "chunk_id": f"{document_id}_{chunk_index}",
        "text": text,
        "metadata": {
            "document_id": document_id,
            "page_number": page_number,
            "chunk_index": chunk_index,
            "filename": "test.pdf",
        },
        "similarity_score": 0.9,
    }


def test_detects_overlapping_adjacent_chunks():
    shared_text = "This is a shared passage " * 10

    first = make_chunk(
        "Beginning of the document. " + shared_text,
        0,
    )

    second = make_chunk(
        shared_text + "End of the document.",
        1,
    )

    assert AnswerGenerationService.are_redundant_chunks(
        first,
        second,
    )


def test_does_not_remove_distinct_passages_from_same_page():
    first = make_chunk(
        "The library recorded 4800 visitor visits during the quarter.",
        0,
    )

    second = make_chunk(
        "The library allocated 30000 rupees for the catalogue system.",
        1,
    )

    assert not AnswerGenerationService.are_redundant_chunks(
        first,
        second,
    )


def test_does_not_compare_different_pages():
    shared_text = "This is a shared passage " * 10

    first = make_chunk(
        "Beginning. " + shared_text,
        0,
        page_number=1,
    )

    second = make_chunk(
        shared_text + "Ending.",
        1,
        page_number=2,
    )

    assert not AnswerGenerationService.are_redundant_chunks(
        first,
        second,
    )


def test_does_not_compare_different_documents():
    shared_text = "This is a shared passage " * 10

    first = make_chunk(
        "Beginning. " + shared_text,
        0,
        document_id="doc-1",
    )

    second = make_chunk(
        shared_text + "Ending.",
        1,
        document_id="doc-2",
    )

    assert not AnswerGenerationService.are_redundant_chunks(
        first,
        second,
    )


def test_filter_keeps_highest_ranked_chunk():
    shared_text = "This is a shared passage " * 10

    first = make_chunk(
        "Beginning. " + shared_text,
        0,
    )

    second = make_chunk(
        shared_text + "Ending.",
        1,
    )

    third = make_chunk(
        "A completely different passage about library membership.",
        2,
    )

    results = AnswerGenerationService.filter_redundant_chunks(
        [first, second, third],
        top_k=3,
    )

    assert len(results) == 2
    assert results[0]["chunk_id"] == first["chunk_id"]
    assert results[1]["chunk_id"] == third["chunk_id"]


def test_filter_preserves_top_k_limit():
    chunks = [
        make_chunk(
            f"Distinct passage number {index} with unique information.",
            index,
        )
        for index in range(5)
    ]

    results = AnswerGenerationService.filter_redundant_chunks(
        chunks,
        top_k=2,
    )

    assert len(results) == 2
