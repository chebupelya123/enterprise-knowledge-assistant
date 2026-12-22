
from pathlib import Path

from knowledge_assistant.core.config import settings
from knowledge_assistant.ingestion.pipeline import process_directory
from knowledge_assistant.embeddings.embedder import Embedder
from knowledge_assistant.retrieval.vector_store import VectorStore


chunks = process_directory(
    Path("data/raw/company")
)

source = r"data\raw\company\vacation_policy.md"

source_chunks = [
    chunk for chunk in chunks
    if chunk.source == source
]

embedder = Embedder()

embeddings = embedder.embed_documents(
    [chunk.content for chunk in source_chunks]
)

store = VectorStore(settings.DATABASE_URL)

store.replace_source(
    source,
    source_chunks,
    embeddings,
)

print(f"Reindexed: {source}")
print(f"New chunks: {len(source_chunks)}")
