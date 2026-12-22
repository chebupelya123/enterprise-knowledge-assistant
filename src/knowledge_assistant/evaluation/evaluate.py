import json
from pathlib import Path

from knowledge_assistant.ingestion.chunking import Chunk
from knowledge_assistant.ingestion.pipeline import process_directory
from knowledge_assistant.embeddings.embedder import Embedder
from knowledge_assistant.retrieval import reranker
from knowledge_assistant.retrieval.vector_search import semantic_search
from knowledge_assistant.retrieval.bm25 import BM25
from knowledge_assistant.retrieval.fusion import reciprocal_rank_fusion
from knowledge_assistant.retrieval.reranker import Reranker
from knowledge_assistant.evaluation.metrics import (
    recall_at_k,
    mrr,
    ndcg_at_k,
)

def get_sources(results):
    return [Path(chunk.source).name for chunk, _ in results]

def main():
    chunks = process_directory(Path("data/raw/company"))

    embedder = Embedder()
    vectors = embedder.embed_documents(
        [chunk.content for chunk in chunks]
    )

    bm25 = BM25(chunks)
    reranker = Reranker()

    with open("data/evaluation/qa_dataset.json", encoding="utf-8") as f:
        dataset = json.load(f)


    methods = {
        "Vector Search": [],
        "Hybrid Retrieval": [],
        "Hybrid + Reranker": [],
    }

    for item in dataset:
        question = item["question"]
        relevant = set(item["relevant_sources"])

        query_vector = embedder.embed_query(question)

        vector_results = semantic_search(
            query_vector, vectors, chunks, top_k=10
        )

        bm25_results = bm25.search(question, top_k=10)

        hybrid_results = reciprocal_rank_fusion(
            vector_results, bm25_results, top_k=10
        )

        reranker_results = reranker.rerank(
            question, hybrid_results, top_k=5
        )

        results_by_method = {
            "Vector Search": vector_results,
            "Hybrid Retrieval": bm25_results,
            "Hybrid + Reranker": reranker_results,
        }

        for name, results in results_by_method.items():
            sources = get_sources(results)

            methods[name].append({
                "recall": recall_at_k(sources, relevant, 5),
                "mrr": mrr(sources, relevant),
                "ndcg": ndcg_at_k(sources, relevant, 5),
            })

    print("\nRETRIEVAL EVALUATION\n")

    for name, scores in methods.items():
        print(f"\n{name}")

        for metric in ("recall", "mrr", "ndcg"):
            average = sum(s[metric] for s in scores) / len(scores)
            print(f"{metric.upper()}@5: {average:.3f}")

if __name__ == "__main__":
    main()
