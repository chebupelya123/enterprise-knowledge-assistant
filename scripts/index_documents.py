from pathlib import Path

from knowledge_assistant.core.config import settings
from knowledge_assistant.ingestion.sync import sync_directory
from knowledge_assistant.retrieval.vector_store import VectorStore


def main():
    directory = Path("data/raw/company")

    store = VectorStore(settings.DATABASE_URL)

    result = sync_directory(directory, store)

    print("\nIndexing summary:")
    print(f"New documents: {result['new']}")
    print(f"Modified documents: {result['modified']}")
    print(f"Unchanged documents: {result['unchanged']}")
    print(f"Deleted documents: {result['deleted']}")


if __name__ == "__main__":
    main()