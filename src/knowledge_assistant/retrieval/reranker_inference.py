
import torch
from pathlib import Path
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

def load_trained_reranker(model_path: Path):
    device = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path
    )

    model.to(device)
    model.eval()

    return model, tokenizer


def rerank_chunks(
    query,
    candidates,
    model,
    tokenizer,
    top_k=5,
):
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if not candidates:
        return []

    device = torch.device("cpu")

    queries = [query] * len(candidates)
    documents = [
        chunk.content for chunk, _ in candidates
    ]

    encoded = tokenizer(
        queries,
        documents,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )

    encoded = {
        key: value.to(device)
        for key, value in encoded.items()
        if key in {"input_ids", "attention_mask"}
    }

    model.eval()

    with torch.no_grad():
        outputs = model(**encoded)
        scores = outputs.logits.squeeze(-1)

    ranked_indices = torch.argsort(
        scores,
        descending=True,
    )[:top_k]

    return [
        (
            candidates[index][0],
            float(scores[index]),
        )
        for index in ranked_indices.tolist()
    ]
