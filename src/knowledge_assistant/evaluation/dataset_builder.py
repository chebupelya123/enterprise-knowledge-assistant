import json
import random
import re
from pathlib import Path

from knowledge_assistant.ingestion.pipeline import process_directory


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def relevance_score(query: str, content: str) -> float:
    query_words = tokenize(query)
    content_words = tokenize(content)

    if not query_words:
        return 0.0

    return len(query_words & content_words) / len(query_words)


def build_reranker_dataset(
    qa_path: Path,
    documents_path: Path,
    output_path: Path,
    seed: int = 42,
) -> int:
    random.seed(seed)

    chunks = process_directory(documents_path)

    with qa_path.open("r", encoding="utf-8") as file:
        qa_data = json.load(file)

    dataset = []

    for item in qa_data:
        query = item["question"]
        relevant_sources = set(item["relevant_sources"])

        positive_chunks = [
            chunk for chunk in chunks
            if Path(chunk.source).name in relevant_sources
            and relevance_score(query, chunk.content) >= 0.2
        ]

        negative_chunks = [
            chunk for chunk in chunks
            if Path(chunk.source).name not in relevant_sources
        ]

        if not positive_chunks or not negative_chunks:
            continue

        for positive in positive_chunks:
            negative = random.choice(negative_chunks)

            dataset.append({
                "query": query,
                "positive": positive.content,
                "negative": negative.content,
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(dataset, file, ensure_ascii=False, indent=2)

    return len(dataset)