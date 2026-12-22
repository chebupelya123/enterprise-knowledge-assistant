from dataclasses import dataclass

from knowledge_assistant.embeddings.embedder import Embedder
from knowledge_assistant.retrieval.reranker import Reranker
from knowledge_assistant.retrieval.vector_store import VectorStore
from knowledge_assistant.ingestion.chunking import Chunk

from knowledge_assistant.generation.context_builder import build_context
from knowledge_assistant.generation.rag_generator import RAGGenerator
from knowledge_assistant.generation.llm_client import LLMResponse


@dataclass
class RAGResult:
    response: LLMResponse
    sources: list[str]
    chunks: list[tuple[Chunk, float]]


class RAGPipeline:
    def __init__(
            self,
            embedder: Embedder,
            vector_store: VectorStore,
            reranker: Reranker,
            generator: RAGGenerator | None,
            allowed_sources: list[str] | None = None,
    ):

        self.embedder = embedder
        self.vector_store = vector_store
        self.reranker = reranker
        self.generator = generator
        self.allowed_sources = allowed_sources

    def answer(self, question: str,
               retrieval_top_k: int = 10,
               rerank_top_k: int = 5) -> RAGResult:
        if not question.strip():
            raise ValueError("question cannot be empty")

        if retrieval_top_k <= 0 or rerank_top_k <= 0:
            raise ValueError(
                "retrieval_top_k and rerank_top_k must be positive"
            )

        query_vector = self.embedder.embed_query(question)

        candidates = self.vector_store.search(
            query_vector=query_vector,
            top_k=retrieval_top_k,
            allowed_sources=self.allowed_sources,
        )

        if not candidates:
            return RAGResult(
                response=LLMResponse(
                    content=(
                        "I could not find relevant information "
                        "in the available company documents "
                        "to answer this question."
                    ),
                    model="retrieval",
                ),
                sources=[],
                chunks=[],
            )

        ranked_chunks = self.reranker.rerank(
            query=question,
            candidates=candidates,
            top_k=rerank_top_k,
        )

        if not ranked_chunks:
            return RAGResult(
                response=LLMResponse(
                    content=(
                        "I could not find sufficiently relevant "
                        "information in the company documents "
                        "to answer this question."
                    ),
                    model="retrieval",
                ),
                sources=[],
                chunks=[],
            )


        context = build_context(
            [chunk for chunk , score in ranked_chunks],
        )
        if not context.strip():
            return RAGResult(
                response=LLMResponse(
                    content=(
                        "I could not find sufficient information "
                        "to answer this question."
                    ),
                    model="retrieval",
                ),
                sources=[],
                chunks=[],
            )

        if self.generator is None:
            raise RuntimeError("Answer generation is disabled for this pipeline")

        response = self.generator.generate(
            question=question,
            context=context,
        )

        sources = list(dict.fromkeys(
            chunk.source for chunk, score in ranked_chunks
        ))

        return RAGResult(
            response=response,
            sources=sources,
            chunks=ranked_chunks,
        )
