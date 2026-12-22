from pathlib import Path

from knowledge_assistant.evaluation.dataset_builder import build_reranker_dataset

def main():

    total = build_reranker_dataset(
        qa_path=Path("data/evaluation/qa_dataset.json"),
        documents_path=Path("data/raw/company"),
        output_path=Path("data/evaluation/reranker_dataset.json")
    )
    print(f"Generated training pairs: {total}")


if __name__ == "__main__":
    main()