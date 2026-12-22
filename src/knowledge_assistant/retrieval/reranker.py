from sentence_transformers import CrossEncoder

from knowledge_assistant.ingestion.chunking import Chunk


class Reranker:
    def __init__(self, model_name: str = "Horizon-Labs/multilingual-reranker-small", device:str ="cpu"):
        self.model = CrossEncoder(
            model_name,
            device=device,
            max_length=384,
        )

    def rerank(self, query: str, candidates: list[tuple[Chunk, float]], top_k: int = 5) -> list[tuple[Chunk, float]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not candidates:
            return []


        pairs = [
            (query, chunk.content)
            for chunk, _ in candidates
        ]

        scores = self.model.predict(
            pairs,
            batch_size=4,
            show_progress_bar=False,
        )

        ranked_indices = sorted(
            range(len(candidates)),
            key=lambda i: float(scores[i]),
            reverse=True,
        )[:top_k]

        return [
            (candidates[i][0], float(scores[i]))
            for i in ranked_indices
        ]