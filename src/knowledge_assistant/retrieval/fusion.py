from knowledge_assistant.ingestion.chunking import Chunk

def reciprocal_rank_fusion(
        vector_results: list[tuple[Chunk, float]],
        bm25_results: list[tuple[Chunk, float]],
        top_k: int=5,
        rrf_k: int = 60,
) -> list[tuple[Chunk, float]]:

    if top_k <= 0 or rrf_k <= 0:
        raise ValueError("top_k and rrf_k must be positive")

    scores = {}
    chunks_by_key = {}


    for results in (vector_results, bm25_results):
        for rank, (chunk, _) in enumerate(results, start=1):

            key = (chunk.source, chunk.chunk_index)

            chunks_by_key[key] = chunk

            scores[key] = scores.get(key, 0.0) + (1 / (rrf_k + rank))

    ranked_keys = sorted(
        scores,
        key=lambda key: scores[key],
        reverse=True,
    )[:top_k]
    return [(chunks_by_key[key], scores[key]) for key in ranked_keys]