from knowledge_assistant.generation.llm_client import (
LLMResponse,LLMMessage,LLMClient
)

from knowledge_assistant.generation.prompts import (
SYSTEM_PROMPT, build_rag_prompt
)


class RAGGenerator:
    def __init__(self,llm_client: LLMClient):
        self.llm_client = llm_client

    def generate(
            self,
            question: str,
            context: str,
    ) -> LLMResponse:

        if not question.strip():
            raise ValueError("Question must not be empty.")

        if not context.strip():
            raise ValueError("Context must not be empty.")

        prompt = build_rag_prompt(
            question = question,
            context = context,
        )
        messages = [
            LLMMessage(
                role="system",
                content=SYSTEM_PROMPT,
            ),
            LLMMessage(
                role="user",
                content=prompt,
            ),
        ]

        return self.llm_client.generate(
            messages = messages,
            temperature = 0.2,
            max_tokens = 1024,
        )