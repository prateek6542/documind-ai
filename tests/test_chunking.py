
import pytest

from app.services.chunking import chunk_text


def test_empty_text():
    result = chunk_text("")

    assert result == []


def test_short_text():
    text = "DocuMind AI is an intelligent document assistant."

    result = chunk_text(text)

    assert len(result) == 1
    assert result[0] == text


def test_large_text_creates_multiple_chunks():
    text = " ".join(["DocuMind"] * 500)

    result = chunk_text(
        text,
        chunk_size=100,
        overlap=20,
    )

    assert len(result) > 1
    assert all(len(chunk) <= 100 for chunk in result)


def test_chunks_have_overlapping_content():
    text = " ".join([f"word{i}" for i in range(50)])

    result = chunk_text(
        text,
        chunk_size=100,
        overlap=30,
    )

    assert len(result) > 1

    # Check that some content is shared between
    # consecutive chunks.
    assert any(
        word in result[1]
        for word in result[0].split()[-5:]
    )


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("Hello", chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("Hello", chunk_size=100, overlap=100)


def test_negative_overlap():
    with pytest.raises(ValueError):
        chunk_text("Hello", chunk_size=100, overlap=-1)


def test_non_string_input():
    with pytest.raises(TypeError):
        chunk_text(None)
