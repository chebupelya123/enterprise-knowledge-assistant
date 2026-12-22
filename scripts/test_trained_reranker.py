from pathlib import Path

from knowledge_assistant.retrieval.reranker_inference import (
    load_trained_reranker,
    rerank_chunks,
)
from knowledge_assistant.embeddings.embedder import Embedder
from knowledge_assistant.retrieval.vector_search import semantic_search
from knowledge_assistant.ingestion.pipeline import process_directory

def main():
    model_path = Path("models/reranker")

    model, tokenizer = load_trained_reranker(model_path)

    chunks = process_directory(Path("data/raw/company"))

    query = "How many vacation days do employees receive?"

    embedder = Embedder()

    document_vectors = embedder.embed_documents(
        [chunk.content for chunk in chunks]
    )

    query_vector = embedder.embed_query(query)

    candidates = semantic_search(
        query_vector=query_vector,
        document_vectors=document_vectors,
        chunks=chunks,
        top_k=10,
    )

    results = rerank_chunks(
        query=query,
        candidates=candidates,
        model=model,
        tokenizer=tokenizer,
        top_k=5,
    )

    for chunk, score in results:
        print(f"\nScore: {score:.4f}")
        print(f"Source: {chunk.source}")
        print(f"Content: {chunk.content[:200]}")

if __name__ == "__main__":
    main()