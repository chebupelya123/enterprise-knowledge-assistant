import math
import re
from collections import Counter

from sympy.physics.units import frequency

from knowledge_assistant.ingestion.chunking import Chunk


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b

        self.documents = [
            tokenize(chunk.content) for chunk in chunks
        ]

        self.doc_lengths = [
            len(document) for document in self.documents
        ]

        self.avgdl =(
            sum(self.doc_lengths) / len(self.doc_lengths)
            if self.doc_lengths else 0
        )

        self.doc_freq = Counter()

        for document in self.documents:
            self.doc_freq.update(set(document))

    def search(
            self,
            query: str,
            top_k: int = 5,
    ) -> list[tuple[Chunk, float]]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_tokens = tokenize(query)
        scores = []

        total_docs = len(self.documents)

        for index, document in enumerate(self.documents):
            term_counts = Counter(document)
            score = 0.0

            for term in query_tokens:
                frequency = term_counts[term]

                if frequency == 0:
                    continue

                df = self.doc_freq[term]

                idf = math.log(
                    1 + (total_docs - df + 0.5) / (df + 0.5)
                )

                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * self.doc_lengths[index] / self.avgdl
                )

                score += idf * (frequency * (self.k1 + 1)/ denominator)

            scores.append(score)

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            (self.chunks[i], scores[i])
            for i in top_indices
        ]