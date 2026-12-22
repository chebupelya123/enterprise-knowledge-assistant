import hashlib
from pathlib import Path

from knowledge_assistant.ingestion.chunking import split_text_by_sentences, Chunk
from knowledge_assistant.ingestion.loaders import load_document_directory
from knowledge_assistant.ingestion.cleaners import clean_text
from knowledge_assistant.embeddings.embedder import Embedder
from knowledge_assistant.retrieval.vector_store import VectorStore


def calculate_hash(content: str) -> str:
    return hashlib.sha256(content.encode('utf-8')).hexdigest()

def prepare_documents(directory: Path) -> dict:
    documents = load_document_directory(directory)

    prepared = {}

    for document in documents:
        content = clean_text(document.content)
        content_hash = calculate_hash(content)

        prepared[document.source] = {
            "hash": content_hash,
            "content": content,
            "metadata": document.metadata,
        }

    return prepared

def detect_changes(
        prepared_documents: dict,
        existing_hashes: dict[str, str],
) -> dict:

    new_documents = []
    modified_documents = []
    unchanged_documents = []

    for source, document in prepared_documents.items():
        current_hash = document["hash"]
        existing_hash = existing_hashes.get(source)

        if existing_hash is None:
            new_documents.append(source)

        elif existing_hash != current_hash:
            modified_documents.append(source)

        else:
            unchanged_documents.append(source)

    deleted_documents = [
        source
        for source in existing_hashes
        if source not in prepared_documents
    ]

    return {
        "new": new_documents,
        "modified": modified_documents,
        "unchanged": unchanged_documents,
        "deleted": deleted_documents,
    }

def sync_directory(
        directory: Path,
        store:VectorStore,
) -> dict:

    print("Preparing documents...")

    prepared = prepare_documents(directory)

    print("Detecting changes...")

    existing_hashes = store.get_document_hashes()

    changes = detect_changes(prepared, existing_hashes)

    embedder = Embedder()

    indexed = 0

    documents_to_index = changes["new"] + changes["modified"]

    for source in documents_to_index:
        document = prepared[source]

        chunk_texts = split_text_by_sentences(
            document["content"]
        )

        chunks = [
            Chunk(
                content=chunk_text,
                source=source,
                chunk_index=index,
                metadata=document["metadata"].copy(),
            )
            for index, chunk_text in enumerate(chunk_texts)
        ]

        if not chunks:
            raise ValueError(
                f"No chunks generated for document: {source}"
            )

        embeddings = embedder.embed_documents(
            [chunk.content for chunk in chunks]
        )

        store.replace_source_with_hash(
            source=source,
            content_hash=document["hash"],
            chunks=chunks,
            embeddings=embeddings,
        )

        indexed += 1

    for source in changes["deleted"]:
        store.remove_documents(source)

    result = {
        "new": len(changes["new"]),
        "modified": len(changes["modified"]),
        "unchanged": len(changes["unchanged"]),
        "deleted": len(changes["deleted"]),
        "indexed": indexed,
    }

    print("Synchronization completed!")
    print(result)

    return result