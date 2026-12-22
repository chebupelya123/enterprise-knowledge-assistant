from fastapi.testclient import TestClient
from pydantic import SecretStr

from knowledge_assistant.api.app import create_app
from knowledge_assistant.core.config import Settings
from knowledge_assistant.generation.llm_client import LLMResponse
from knowledge_assistant.generation.rag_pipeline import RAGResult


class FakeService:
    def __init__(self, error=None):
        self.error = error
        self.questions = []

    def ask(self, question):
        self.questions.append(question)
        if self.error:
            raise self.error
        return RAGResult(
            response=LLMResponse("Answer grounded in [S1].", "test-model"),
            sources=["policy.md"],
            chunks=[],
        )


def make_settings(**overrides):
    return Settings(_env_file=None, **overrides)


def test_api_validates_request_and_returns_answer_sources_and_latency():
    service = FakeService()
    client = TestClient(create_app(service, make_settings()))

    response = client.post("/api/ask", json={"question": " What is the policy? "})

    assert response.status_code == 200
    assert response.json()["answer"] == "Answer grounded in [S1]."
    assert response.json()["sources"] == [{"path": "policy.md"}]
    assert response.json()["latency_ms"] >= 0
    assert service.questions == ["What is the policy?"]
    assert response.headers["x-content-type-options"] == "nosniff"


def test_frontend_and_local_assets_are_served_with_security_policy():
    client = TestClient(create_app(FakeService(), make_settings()))

    page = client.get("/")
    script = client.get("/assets/app.js")

    assert page.status_code == 200
    assert "Northstar Knowledge Assistant" in page.text
    assert script.status_code == 200
    assert "textContent" in script.text
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]


def test_api_rejects_empty_or_oversized_question():
    client = TestClient(create_app(FakeService(), make_settings()))

    assert client.post("/api/ask", json={"question": "   "}).status_code == 422
    assert client.post("/api/ask", json={"question": "x" * 4001}).status_code == 422


def test_api_requires_configured_bearer_token():
    client = TestClient(
        create_app(
            FakeService(),
            make_settings(API_BEARER_TOKEN=SecretStr("test-secret")),
        )
    )

    assert client.post("/api/ask", json={"question": "Question"}).status_code == 401
    response = client.post(
        "/api/ask",
        json={"question": "Question"},
        headers={"Authorization": "Bearer test-secret"},
    )
    assert response.status_code == 200


def test_api_hides_unexpected_backend_error_details():
    client = TestClient(
        create_app(FakeService(RuntimeError("private database detail")), make_settings())
    )

    response = client.post("/api/ask", json={"question": "Question"})

    assert response.status_code == 503
    assert "private database detail" not in response.text


def test_production_api_requires_token_and_debug_off():
    try:
        make_settings(
            APP_ENV="production",
            DEBUG=False,
            POSTGRES_PASSWORD=SecretStr("non-default-test-password"),
        )
    except ValueError as exc:
        assert "API_BEARER_TOKEN" in str(exc)
    else:
        raise AssertionError("Production settings accepted a missing token")


def test_production_api_requires_document_allowlist():
    try:
        make_settings(
            APP_ENV="production",
            DEBUG=False,
            POSTGRES_PASSWORD=SecretStr("non-default-test-password"),
            API_BEARER_TOKEN=SecretStr("test-api-token"),
        )
    except ValueError as exc:
        assert "DOCUMENT_ALLOWED_SOURCES" in str(exc)
    else:
        raise AssertionError("Production settings accepted an unrestricted corpus")

