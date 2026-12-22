import asyncio

from mcp.client import Client

from knowledge_assistant.generation.llm_client import LLMResponse
from knowledge_assistant.generation.rag_pipeline import RAGResult
from knowledge_assistant.mcp_server import create_mcp_server


class FakeService:
    def __init__(self):
        self.pipeline = FakePipeline()

    def ask(self, question):
        self.pipeline.asked_questions.append(question)
        return RAGResult(
            response=LLMResponse(content="Grounded answer [S1]", model="test-model"),
            sources=["policy.pdf"],
            chunks=[],
        )


class FakePipeline:
    def __init__(self):
        self.asked_questions = []
        self.embedder = FakeEmbedder()
        self.vector_store = FakeVectorStore()
        self.reranker = FakeReranker()
        self.allowed_sources = None


class FakeEmbedder:
    def embed_query(self, query):
        return [0.1, 0.2]


class FakeChunk:
    source = "policy.pdf"
    chunk_index = 2
    content = "The policy says ..."


class FakeVectorStore:
    def __init__(self):
        self.top_k = None

    def search(self, query_vector, top_k, allowed_sources=None):
        self.top_k = top_k
        return [(FakeChunk(), 0.8)]


class FakeReranker:
    def rerank(self, query, candidates, top_k):
        return candidates[:top_k]


def test_mcp_tools_list_and_call_over_in_memory_protocol_client():
    service = FakeService()
    server = create_mcp_server(service)

    async def exercise_tools():
        async with Client(server) as client:
            tools = await client.list_tools()
            names = {tool.name for tool in tools.tools}
            assert names == {"ask_assistant", "search_documents"}

            answer = await client.call_tool(
                "ask_assistant", {"question": "What is the policy?"}
            )
            passages = await client.call_tool(
                "search_documents", {"query": "policy", "top_k": 3}
            )
            return answer.structured_content, passages.structured_content

    answer, passages = asyncio.run(exercise_tools())

    assert answer["answer"] == "Grounded answer [S1]"
    assert answer["sources"] == ["policy.pdf"]
    assert passages["results"][0]["source"] == "policy.pdf"
    assert service.pipeline.vector_store.top_k == 10


def test_mcp_search_rejects_invalid_top_k():
    service = FakeService()
    server = create_mcp_server(service)

    async def exercise_invalid_call():
        async with Client(server) as client:
            return await client.call_tool(
                "search_documents", {"query": "policy", "top_k": 21}
            )

    result = asyncio.run(exercise_invalid_call())
    assert result.is_error
