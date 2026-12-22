from pathlib import Path

from knowledge_assistant.ingestion.loaders import load_document_directory
from knowledge_assistant.ingestion.cleaners import clean_text
from knowledge_assistant.ingestion.chunking import Chunk, split_text, split_text_by_sentences


def process_directory(
        directory: Path,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        strategy: str = "sentence",
) -> list[Chunk]:

    documents = load_document_directory(directory)
    all_chunks = []

    for document in documents:
        cleaned_content = clean_text(document.content)

        if strategy == "sentence":
            text_chunks = split_text_by_sentences(
                cleaned_content,
                chunk_size,
                chunk_overlap
            )
        elif strategy == "character":
            text_chunks = split_text(
                cleaned_content,
                chunk_size,
                chunk_overlap,
            )
        else:
            raise ValueError(f"Unknown strategy {strategy}")


        for index, content in enumerate(text_chunks):
            all_chunks.append(Chunk(
                content=content,
                source=document.source,
                chunk_index=index,
                metadata=document.metadata.copy(),
            ))

    return  all_chunks