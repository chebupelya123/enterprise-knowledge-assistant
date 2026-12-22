from knowledge_assistant.core.config import settings

from knowledge_assistant.embeddings.embedder import Embedder
from knowledge_assistant.retrieval.vector_store import VectorStore
from knowledge_assistant.retrieval.reranker import Reranker
from knowledge_assistant.generation.service import RAGService
from knowledge_assistant.generation.gemini_client import GeminiClient
from knowledge_assistant.generation.rag_generator import RAGGenerator
from knowledge_assistant.generation.rag_pipeline import RAGPipeline


def create_rag_pipeline(include_generator: bool = True) -> RAGPipeline:
    embedder = Embedder()

    vector_store = VectorStore(
        database_url=settings.DATABASE_URL,
    )

    reranker = Reranker()

    generator = None
    if include_generator:
        llm_client = GeminiClient()
        generator = RAGGenerator(llm_client)


    return RAGPipeline(
        embedder=embedder,
        vector_store=vector_store,
        reranker=reranker,
        generator=generator,
        allowed_sources=settings.DOCUMENT_ALLOWED_SOURCES or None,
    )

def create_rag_service() -> RAGService:
    pipeline = create_rag_pipeline()
    return RAGService(pipeline=pipeline)


