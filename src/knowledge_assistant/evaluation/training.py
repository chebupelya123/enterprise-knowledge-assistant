import torch

from torch.optim import AdamW
from torch.utils.data import DataLoader

from knowledge_assistant.evaluation.reranker_collator import RerankerCollator
from knowledge_assistant.evaluation.losses import pairwise_ranking_loss


def validate_model(model, dataloader, device):
    if len(dataloader) == 0:
        raise ValueError("Validation dataset is empty")

    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            scores = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            loss = pairwise_ranking_loss(scores)
            total_loss += loss.item()

    return total_loss / len(dataloader)


def train_model(
    model,
    tokenizer,
    train_dataset,
    validation_dataset,
    epochs=3,
    batch_size=2,
    learning_rate=2e-5,
):
    if len(train_dataset) == 0:
        raise ValueError("Training dataset is empty")

    if len(validation_dataset) == 0:
        raise ValueError("Validation dataset is empty")

    device = torch.device("cpu")
    model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
    )

    collator = RerankerCollator(tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            optimizer.zero_grad()

            scores = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            loss = pairwise_ranking_loss(scores)
            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        validation_loss = validate_model(
            model,
            validation_loader,
            device,
        )

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {validation_loss:.4f}"
        )

    return model