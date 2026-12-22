"""MCP tools that expose the knowledge assistant to MCP clients."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from mcp.server import MCPServer

if TYPE_CHECKING:
    from knowledge_assistant.generation.service import RAGService

logger = logging.getLogger(__name__)


class AskAssistantOutput(TypedDict):
    answer: str
    model: str
    sources: list[str]


class SearchResult(TypedDict):
    source: str
    chunk_index: int
    score: float
    content: str


class SearchDocumentsOutput(TypedDict):
    query: str
    results: list[SearchResult]


def create_mcp_server(service: RAGService | None = None) -> MCPServer:
    """Build an MCP server; construct the RAG stack only on first tool call."""
    current_service = service

    def get_service() -> RAGService:
        nonlocal current_service
        if current_service is None:
            from knowledge_assistant.generation.factory import create_rag_service

            current_service = create_rag_service()
        return current_service

    server = MCPServer(
        "enterprise-knowledge-assistant",
        instructions=(
            "Answer company knowledge questions through the assistant tools. "
            "Answers are grounded in indexed company documents and include sources."
        ),
        log_level="WARNING",
    )

    @server.tool()
    def ask_assistant(question: str) -> AskAssistantOutput:
        try:
            result = get_service().ask(question)
        except ValueError:
            raise
        except Exception as exc:
            logger.exception("MCP ask_assistant tool failed")
            raise RuntimeError("The assistant could not process this question.") from exc

        return {
            "answer": result.response.content,
            "model": result.response.model,
            "sources": [Path(source).name for source in result.sources],
        }

    @server.tool()
    def search_documents(query: str, top_k: int = 5) -> SearchDocumentsOutput:
        """Retrieve and rerank relevant document passages without generating an answer."""
        if not query.strip():
            raise ValueError("Query must not be empty.")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20.")

        try:
            pipeline = get_service().pipeline
            query_vector = pipeline.embedder.embed_query(query)
            candidates = pipeline.vector_store.search(
                query_vector=query_vector,
                top_k=max(top_k, 10),
                allowed_sources=pipeline.allowed_sources,
            )
            ranked = pipeline.reranker.rerank(
                query=query,
                candidates=candidates,
                top_k=top_k,
            )
        except Exception as exc:
            logger.exception("MCP search_documents tool failed")
            raise RuntimeError("Document search could not be completed.") from exc

        return {
            "query": query,
            "results": [
                {
                    "source": Path(chunk.source).name,
                    "chunk_index": chunk.chunk_index,
                    "score": score,
                    "content": chunk.content,
                }
                for chunk, score in ranked
            ],
        }

    return server


mcp = create_mcp_server()


def main() -> None:
    """Run the MCP server over stdio for local MCP hosts."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
