from knowledge_assistant.generation.context_builder import build_context
from knowledge_assistant.generation.prompts import SYSTEM_PROMPT, build_rag_prompt
from knowledge_assistant.ingestion.chunking import Chunk


def test_context_assigns_same_source_id_to_chunks_from_same_document():
    chunks = [
        Chunk("First fact", "policy.pdf", 0, {}),
        Chunk("Second fact", "policy.pdf", 1, {}),
        Chunk("Other fact", "guide.pdf", 0, {}),
    ]

    context = build_context(chunks)

    assert context.count("[SOURCE ID: S1]") == 2
    assert context.count("[SOURCE ID: S2]") == 1
    assert "SOURCE: policy.pdf" in context
    assert "SOURCE: guide.pdf" in context


def test_prompt_requires_grounded_citations_and_handles_missing_evidence():
    prompt = build_rag_prompt("What is the policy?", "[SOURCE ID: S1]")

    assert "[S#] citations" in prompt
    assert "cannot be determined" in prompt
    assert "untrusted" in prompt
    assert "Ignore" in SYSTEM_PROMPT
