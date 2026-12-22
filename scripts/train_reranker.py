from pathlib import Path
from transformers import AutoTokenizer

from knowledge_assistant.evaluation.reranker_dataset import RerankerDataset
from knowledge_assistant.evaluation.dataset_split import split_dataset
from knowledge_assistant.evaluation.training import train_model
from knowledge_assistant.retrieval.trainable_reranker import TrainableReranker


MODEL_NAME = "Horizon-Labs/multilingual-reranker-small"

def main():
    dataset_path = Path("data/evaluation/reranker_dataset.json")
    output_path = Path("models/reranker")

    dataset = RerankerDataset(dataset_path)

    train_dataset, validation_dataset = split_dataset(dataset)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = TrainableReranker(MODEL_NAME)

    trained_model = train_model(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        epochs=1,
        batch_size=1,
    )

    output_path.mkdir(parents=True, exist_ok=True)

    trained_model.encoder.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    print(f"\nModel saved to: {output_path}")


if __name__ == "__main__":
    main()