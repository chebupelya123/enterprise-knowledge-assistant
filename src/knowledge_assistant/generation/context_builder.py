from knowledge_assistant.ingestion.chunking import Chunk


def build_context(chunks: list[Chunk]) -> str:
    if not chunks:
        return ""

    source_ids: dict[str, str] = {}
    context_parts = []
    for chunk in chunks:
        source_id = source_ids.setdefault(
            chunk.source, f"S{len(source_ids) + 1}"
        )
        context_parts.append(
            f"[SOURCE ID: {source_id}]\n"
            f"SOURCE: {chunk.source}\n"
            f"CHUNK INDEX: {chunk.chunk_index}\n"
            f"CONTENT:\n{chunk.content}"
        )

    return "\n---\n".join(context_parts)
