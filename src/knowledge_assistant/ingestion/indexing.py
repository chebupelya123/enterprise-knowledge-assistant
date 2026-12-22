from pathlib import Path

from knowledge_assistant.ingestion.pipeline import process_directory
from knowledge_assistant.embeddings.embedder import Embedder
from knowledge_assistant.retrieval.vector_store import VectorStore


def index_directory(
    directory: Path,
    store: VectorStore,
) -> int:

    print("Loading and processing documents...")

    chunks = process_directory(directory)

    if not chunks:
        raise ValueError("No document chunks found")

    print(f"Processed chunks: {len(chunks)}")

    print("Creating embeddings...")

    embedder = Embedder()

    texts = [chunk.content for chunk in chunks]

    embeddings = embedder.embed_documents(texts)

    print("Updating vector database...")

    store.replace_all(chunks, embeddings)

    print("Indexing completed!")

    return len(chunks)