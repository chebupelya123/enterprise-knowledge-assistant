from sentence_transformers import SentenceTransformer
import numpy as np


class Embedder:
    def __init__(
            self,
            model_name: str = "intfloat/multilingual-e5-small",
            device: str = "cpu",
    ):
        self.model = SentenceTransformer(model_name, device=device)

    def embed_documents(
        self,
        texts: list[str],
    ) -> np.ndarray:
        prepared_texts = [
            f"passage: {text}" for text in texts
        ]

        return self.model.encode(
            prepared_texts,
            batch_size=4,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(
            f"query: {text}",
            normalize_embeddings=True,
            convert_to_numpy=True,
        )