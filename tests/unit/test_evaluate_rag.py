import json

import numpy as np

from knowledge_assistant.generation.llm_client import LLMResponse
from scripts import evaluate_rag


class FakeEmbedder:
    def embed_documents(self, texts):
        return np.ones((len(texts), 2))

    def embed_query(self, question):
        return np.ones(2)


class FakeReranker:
    def rerank(self, query, candidates, top_k):
        return candidates[:top_k]


class FakeGenerator:
    def generate(self, question, context):
        return LLMResponse("The policy states 20 days [S1].", "fake-model")


class FakePipeline:
    embedder = FakeEmbedder()
    reranker = FakeReranker()
    generator = FakeGenerator()


def test_evaluation_writes_retrieval_generation_and_human_review_outputs(
    tmp_path, monkeypatch
):
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "policy.md").write_text("Employees receive 20 days.", encoding="utf-8")
    dataset = tmp_path / "qa.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "question": "How many days?",
                    "relevant_sources": ["policy.md"],
                    "reference_answer": "Employees receive 20 days.",
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "knowledge_assistant.generation.factory.create_rag_pipeline",
        lambda include_generator: FakePipeline(),
    )
    monkeypatch.setattr(evaluate_rag, "load_trained_reranker", lambda path: (object(), object()))
    monkeypatch.setattr(
        evaluate_rag,
        "rerank_chunks",
        lambda query, candidates, model, tokenizer, top_k: candidates[:top_k],
    )
    output = tmp_path / "reports" / "latest.json"

    report = evaluate_rag.run_evaluation(
        dataset, documents, tmp_path / "model", output
    )

    assert report["retrieval_summary"]["vector"]["recall_at_5"] == 1
    assert report["generation_summary"]["citation_validity"] == 1
    assert report["generation_summary"]["relevant_citation_recall"] == 1
    assert output.is_file()
    assert output.with_name("generation_review.csv").is_file()

