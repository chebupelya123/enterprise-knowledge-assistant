from knowledge_assistant.generation import create_rag_service


def main():
    print("Initializing RAG Service..")

    service = create_rag_service()

    question = "What is the company vacation policy?"

    print(f"Question: {question}")
    print("\nGenerating answer...\n")

    result = service.ask(question)

    print("=" * 60)
    print("ANSWER")
    print("=" * 60)


    print(result.response.content)

    print("\n" + "=" * 60)
    print("SOURCES")
    print("=" * 60)

    for source in result.sources:
        print(f"- {source}")

    print("\n" + "=" * 60)
    print("RETRIEVED CHUNKS")
    print("=" * 60)

    for chunk, score in result.chunks:
        print(f"\nSource: {chunk.source}")
        print(f"Chunk index: {chunk.chunk_index}")
        print(f"Reranker score: {score:.4f}")
        print(f"Content: {chunk.content[:300]}")


if __name__ == "__main__":
    main()