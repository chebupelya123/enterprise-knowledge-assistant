"""LangGraph orchestration for the existing retrieval-augmented pipeline."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

if TYPE_CHECKING:
    from knowledge_assistant.generation.rag_pipeline import RAGPipeline, RAGResult

logger = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    """Data passed between the agent's validation and answer nodes."""

    question: str
    result: Any
    error: str | None


class RAGAgent:
    """Validate a question, route it, and call the established RAG pipeline."""

    def __init__(self, pipeline: RAGPipeline):
        self.pipeline = pipeline
        builder = StateGraph(AgentState)
        builder.add_node("validate", self._validate)
        builder.add_node("answer", self._answer)
        builder.add_node("handle_error", self._handle_error)
        builder.add_edge(START, "validate")
        builder.add_conditional_edges(
            "validate",
            self._route_after_validation,
            {"answer": "answer", "handle_error": "handle_error"},
        )
        builder.add_edge("answer", END)
        builder.add_edge("handle_error", END)
        self.graph = builder.compile()

    @staticmethod
    def _validate(state: AgentState) -> dict:
        question = state.get("question", "")
        if not isinstance(question, str) or not question.strip():
            return {"error": "Question must not be empty."}
        return {"question": question.strip(), "error": None}

    @staticmethod
    def _route_after_validation(
        state: AgentState,
    ) -> Literal["answer", "handle_error"]:
        return "handle_error" if state.get("error") else "answer"

    def _answer(self, state: AgentState) -> dict:
        try:
            result = self.pipeline.answer(question=state["question"])
            return {"result": result, "error": None}
        except Exception as exc:
            logger.exception("RAG agent failed while answering")
            return {"result": None, "error": str(exc) or type(exc).__name__}

    @staticmethod
    def _handle_error(state: AgentState) -> dict:
        return {"result": None, "error": state.get("error") or "Agent failed."}

    def invoke(self, question: str) -> AgentState:
        return self.graph.invoke({"question": question, "result": None, "error": None})


class AgentExecutionError(RuntimeError):
    """Raised when the graph cannot produce a RAG result."""


def require_result(state: AgentState) -> RAGResult:
    if state.get("error"):
        if state["error"] == "Question must not be empty.":
            raise ValueError(state["error"])
        raise AgentExecutionError(state["error"])
    result = state.get("result")
    if result is None:
        raise AgentExecutionError("Agent completed without a RAG result.")
    return result
