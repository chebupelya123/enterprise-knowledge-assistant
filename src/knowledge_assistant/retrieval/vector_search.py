import numpy as np
from knowledge_assistant.ingestion.chunking import Chunk


def semantic_search(
        query_vector: np.ndarray,
        document_vectors: np.ndarray,
        chunks: list[Chunk],
        top_k: int = 5,
) -> list[tuple[Chunk, float]]:

    if len(document_vectors) != len(chunks):
        raise ValueError("Vectors and chunks count mismatch")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    scores = np.dot(document_vectors, query_vector)

    top_indices = np.argsort(scores)[::-1][:top_k]

    return [
        (chunks[index], float(scores[index]))
        for index in top_indices
    ]