import random
from torch.utils.data import random_split
import torch

from knowledge_assistant.evaluation.losses import pairwise_ranking_loss


import random

from torch.utils.data import Subset


def split_dataset(dataset, train_ratio=0.8, seed=42):
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")

    # Варианты одного вопроса должны оставаться в одной части выборки.
    query_groups = {}

    for index, item in enumerate(dataset.data):
        query = item["query"]
        query_groups.setdefault(query, []).append(index)

    queries = list(query_groups)

    if len(queries) < 2:
        raise ValueError("At least two unique queries are required")

    random.Random(seed).shuffle(queries)

    train_count = int(len(queries) * train_ratio)
    train_count = max(1, min(train_count, len(queries) - 1))

    train_queries = set(queries[:train_count])
    validation_queries = set(queries[train_count:])

    train_indices = [
        index
        for query in train_queries
        for index in query_groups[query]
    ]

    validation_indices = [
        index
        for query in validation_queries
        for index in query_groups[query]
    ]

    return (
        Subset(dataset, train_indices),
        Subset(dataset, validation_indices),
    )

def evaluate_model(
        model,
        dataloader,
        device,
):
    model.eval()

    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            scores = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            loss = pairwise_ranking_loss(scores)
            total_loss += loss.item()

    if len(dataloader) == 0:
        raise ValueError("Validation dataset is empty")

    return total_loss / len(dataloader)
