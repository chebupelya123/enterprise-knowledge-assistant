
from knowledge_assistant.generation.gemini_client import GeminiClient
from knowledge_assistant.generation.llm_client import LLMMessage


def main():
    llm = GeminiClient()

    messages = [
        LLMMessage(
            role="system",
            content="You are a helpful corporate knowledge assistant.",
        ),
        LLMMessage(
            role="user",
            content="Explain what RAG is in three sentences.",
        ),
    ]

    response = llm.generate(
        messages=messages,
        temperature=0.2,
        max_tokens=1024,
    )

    print("\nDEBUG: Response details")

    print("Usage:", response.usage)
    print("\nMODEL:", response.model)
    print("\nANSWER:")
    print(response.content)
    print("\nUSAGE:")
    print(response.usage)


if __name__ == "__main__":
    main()
