import re
from pathlib import Path


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def token_f1(prediction: str, reference: str) -> float:
    """A lightweight lexical answer metric; human review is still required."""
    predicted = _tokens(prediction)
    expected = _tokens(reference)
    if not predicted or not expected:
        return 1.0 if not predicted and not expected else 0.0

    predicted_counts: dict[str, int] = {}
    expected_counts: dict[str, int] = {}
    for token in predicted:
        predicted_counts[token] = predicted_counts.get(token, 0) + 1
    for token in expected:
        expected_counts[token] = expected_counts.get(token, 0) + 1
    overlap = sum(
        min(count, expected_counts.get(token, 0))
        for token, count in predicted_counts.items()
    )
    if not overlap:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def citation_metrics(
    answer: str,
    ordered_sources: list[str],
    relevant_sources: set[str],
) -> dict[str, float]:
    """Score IDs cited in the answer against retrieved sources and QA labels."""
    citations = list(dict.fromkeys(re.findall(r"\[S(\d+)\]", answer)))
    cited_indices = [int(value) - 1 for value in citations]
    valid_indices = [index for index in cited_indices if 0 <= index < len(ordered_sources)]
    cited_source_names = {
        Path(ordered_sources[index]).name for index in valid_indices
    }
    precision = len(valid_indices) / len(cited_indices) if cited_indices else 0.0
    recall = (
        len(cited_source_names & relevant_sources) / len(relevant_sources)
        if relevant_sources
        else 0.0
    )
    return {"citation_validity": precision, "relevant_citation_recall": recall}
