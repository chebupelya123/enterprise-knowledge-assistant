import math

def unique_sources(ranked_sources: list[str]) -> list[str]:
    return list(dict.fromkeys(ranked_sources))


def recall_at_k(
        ranked_sources: list[str],
        relevant_sources: set[str],
        k: int = 5,
) -> float:
    if k <= 0:
        raise ValueError("k must be greater than 0")

    if not relevant_sources:
        return 0.0

    top_sources = set(unique_sources(ranked_sources)[:k])

    return len(top_sources & relevant_sources) / len(relevant_sources)



def mrr(
        ranked_sources: list[str],
        relevant_sources: set[str],
) -> float:

    if not relevant_sources:
        return 0.0

    for rank, source in enumerate(
        unique_sources(ranked_sources),
        start = 1
    ):
        if source in relevant_sources:
            return 1 / rank

    return 0.0

def ndcg_at_k(
        ranked_sources: list[str],
        relevant_sources: set[str],
        k: int = 5,
) -> float:
    if k <= 0:
        raise ValueError("k must be greater than 0")

    if not relevant_sources:
        return 0.0

    ranked = unique_sources(ranked_sources)[:k]

    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, source in enumerate(ranked, start = 1)
        if source in relevant_sources
    )

    ideal_count = min(len(relevant_sources), k)

    idcg = sum(
        1/math.log2(rank + 1)
        for rank in range(1,ideal_count + 1)
    )

    return dcg / idcg if idcg else 0.0