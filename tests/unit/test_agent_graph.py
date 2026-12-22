import pytest

from knowledge_assistant.agent.graph import AgentExecutionError, RAGAgent, require_result
from knowledge_assistant.generation.llm_client import LLMResponse
from knowledge_assistant.generation.rag_pipeline import RAGResult


class FakePipeline:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.questions = []

    def answer(self, question):
        self.questions.append(question)
        if self.error:
            raise self.error
        return self.result


def sample_result():
    return RAGResult(
        response=LLMResponse(content="Answer", model="test"),
        sources=["policy.pdf"],
        chunks=[],
    )


def test_agent_routes_valid_question_to_rag_pipeline():
    pipeline = FakePipeline(result=sample_result())
    agent = RAGAgent(pipeline)

    state = agent.invoke("  What is the policy?  ")

    assert pipeline.questions == ["What is the policy?"]
    assert require_result(state).sources == ["policy.pdf"]
    assert state["error"] is None


def test_agent_routes_empty_question_to_error_without_calling_pipeline():
    pipeline = FakePipeline(result=sample_result())
    state = RAGAgent(pipeline).invoke("  ")

    assert pipeline.questions == []
    with pytest.raises(ValueError, match="must not be empty"):
        require_result(state)


def test_agent_captures_pipeline_error_for_service_boundary():
    state = RAGAgent(FakePipeline(error=RuntimeError("backend unavailable"))).invoke("Question")

    with pytest.raises(AgentExecutionError, match="backend unavailable"):
        require_result(state)
