import pytest

from knowledge_assistant.ingestion.chunking import split_text


def test_split_text_returns_chunks():
    chunks = split_text("A" * 120, chunk_size=50, chunk_overlap=10)

    assert len(chunks) == 3
    assert all(len(chunk) <= 50 for chunk in chunks)


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        split_text("Some text", chunk_size=0)

def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_text("Some text", chunk_size=50, chunk_overlap=50)