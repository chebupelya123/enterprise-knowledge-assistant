from dataclasses import dataclass
import re

@dataclass
class Chunk:
    content: str
    source: str
    chunk_index: int
    metadata: dict


def split_text(
        text: str,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError(f"Chunk size must be positive")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between 0 and chunk_size")


    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - chunk_overlap
    return chunks


def split_text_by_sentences(
        text: str,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError(f"Chunk size must be positive")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between 0 and chunk_size")


    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    chunks = []
    current_chunk = []

    for sentence in sentences:
        candidate = " ".join(current_chunk + [sentence])

        if len(candidate) <= chunk_size:
            current_chunk.append(sentence)
            continue
        if current_chunk:
            chunks.append(" ".join(current_chunk))

        overlap = []
        overlap_length = 0

        for previous in reversed(current_chunk):
            if overlap_length + len(previous) + 1 > chunk_overlap:
                break

            overlap.insert(0, previous)
            overlap_length += len(previous) + 1

        current_chunk = overlap + [sentence]

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

