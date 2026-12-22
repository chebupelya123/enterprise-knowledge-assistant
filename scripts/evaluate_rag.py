"""Evaluate retrieval variants and optionally generation against the QA set."""

import argparse
import csv
import json
import logging
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from knowledge_assistant.evaluation.metrics import mrr, ndcg_at_k, recall_at_k
from knowledge_assistant.evaluation.quality import citation_metrics, token_f1
from knowledge_assistant.generation.context_builder import build_context
from knowledge_assistant.ingestion.pipeline import process_directory
from knowledge_assistant.retrieval.bm25 import BM25
from knowledge_assistant.retrieval.fusion import reciprocal_rank_fusion
from knowledge_assistant.retrieval.reranker_inference import (
    load_trained_reranker,
    rerank_chunks,
)
from knowledge_assistant.retrieval.vector_search import semantic_search

logger = logging.getLogger(__name__)


def _source_names(results) -> list[str]:
    return [Path(chunk.source).name for chunk, _ in results]


def _retrieval_scores(results, relevant: set[str]) -> dict[str, float]:
    sources = _source_names(results)
    return {
        "recall_at_5": recall_at_k(sources, relevant, 5),
        "mrr": mrr(sources, relevant),
        "ndcg_at_5": ndcg_at_k(sources, relevant, 5),
    }


def run_evaluation(
    dataset_path: Path,
    documents_path: Path,
    model_path: Path,
    output_path: Path,
    skip_generation: bool = False,
) -> dict:
    from knowledge_assistant.generation.factory import create_rag_pipeline

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not dataset:
        raise ValueError(f"Evaluation dataset is empty: {dataset_path}")
    chunks = process_directory(documents_path)
    bm25 = BM25(chunks)
    pipeline = create_rag_pipeline(include_generator=not skip_generation)
    document_vectors = pipeline.embedder.embed_documents(
        [chunk.content for chunk in chunks]
    )
    fine_model, fine_tokenizer = load_trained_reranker(model_path)

    method_rows: dict[str, list[dict[str, float]]] = {
        "vector": [],
        "hybrid": [],
        "hybrid_base_reranker": [],
        "hybrid_finetuned_reranker": [],
    }
    generation_rows: list[dict] = []
    per_question: list[dict] = []

    for item in dataset:
        question = item["question"]
        relevant = set(item["relevant_sources"])
        started = time.perf_counter()
        query_vector = pipeline.embedder.embed_query(question)
        vector_results = semantic_search(
            query_vector, document_vectors, chunks, top_k=10
        )
        vector_latency = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        lexical_results = bm25.search(question, top_k=10)
        hybrid_results = reciprocal_rank_fusion(
            vector_results, lexical_results, top_k=10
        )
        hybrid_latency = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        base_results = pipeline.reranker.rerank(
            query=question, candidates=hybrid_results, top_k=5
        )
        base_latency = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        fine_results = rerank_chunks(
            question,
            hybrid_results,
            fine_model,
            fine_tokenizer,
            top_k=5,
        )
        fine_latency = (time.perf_counter() - started) * 1000

        results_by_method = {
            "vector": vector_results,
            "hybrid": hybrid_results,
            "hybrid_base_reranker": base_results,
            "hybrid_finetuned_reranker": fine_results,
        }
        for method, results in results_by_method.items():
            method_rows[method].append(_retrieval_scores(results, relevant))

        question_row = {
            "question": question,
            "relevant_sources": sorted(relevant),
            "retrieval": {
                name: {
                    **_retrieval_scores(results, relevant),
                    "sources": _source_names(results),
                }
                for name, results in results_by_method.items()
            },
            "retrieval_latency_ms": {
                "vector": round(vector_latency, 2),
                "hybrid_fusion": round(hybrid_latency, 2),
                "base_reranker": round(base_latency, 2),
                "finetuned_reranker": round(fine_latency, 2),
            },
        }

        if not skip_generation:
            started = time.perf_counter()
            generation_query_vector = pipeline.embedder.embed_query(question)
            generation_candidates = semantic_search(
                generation_query_vector, document_vectors, chunks, top_k=10
            )
            generation_chunks = pipeline.reranker.rerank(
                query=question, candidates=generation_candidates, top_k=5
            )
            response = pipeline.generator.generate(
                question=question,
                context=build_context(
                    [chunk for chunk, _ in generation_chunks]
                ),
            )
            sources = list(dict.fromkeys(
                chunk.source for chunk, _ in generation_chunks
            ))
            generation_latency = (time.perf_counter() - started) * 1000
            citation = citation_metrics(
                response.content, sources, relevant
            )
            row = {
                "question": question,
                "answer": response.content,
                "reference_answer": item.get("reference_answer", ""),
                "sources": sources,
                "answer_token_f1": token_f1(
                    response.content, item.get("reference_answer", "")
                ),
                **citation,
                "latency_ms": round(generation_latency, 2),
                "model": response.model,
                "human_correctness_1_to_5": "",
                "human_groundedness_1_to_5": "",
                "reviewer_notes": "",
            }
            generation_rows.append(row)
            question_row["generation"] = row

        per_question.append(question_row)

    summary = {
        method: {
            metric: statistics.fmean(row[metric] for row in rows)
            for metric in ("recall_at_5", "mrr", "ndcg_at_5")
        }
        for method, rows in method_rows.items()
    }
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path),
        "question_count": len(dataset),
        "retrieval_summary": summary,
        "generation_summary": (
            {
                "answer_token_f1": statistics.fmean(
                    row["answer_token_f1"] for row in generation_rows
                ),
                "citation_validity": statistics.fmean(
                    row["citation_validity"] for row in generation_rows
                ),
                "relevant_citation_recall": statistics.fmean(
                    row["relevant_citation_recall"] for row in generation_rows
                ),
                "mean_latency_ms": statistics.fmean(
                    row["latency_ms"] for row in generation_rows
                ),
            }
            if generation_rows
            else None
        ),
        "questions": per_question,
        "notes": [
            "answer_token_f1 is a lexical overlap indicator, not a semantic correctness score.",
            "Human correctness and groundedness columns are intentionally left blank for review.",
            "Reported latency includes local retrieval and generation but excludes process startup.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if generation_rows:
        review_path = output_path.with_name("generation_review.csv")
        with review_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(generation_rows[0]))
            writer.writeheader()
            writer.writerows(generation_rows)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/evaluation/qa_dataset.json"))
    parser.add_argument("--documents", type=Path, default=Path("data/raw/company"))
    parser.add_argument("--model", type=Path, default=Path("models/reranker"))
    parser.add_argument("--output", type=Path, default=Path("data/evaluation/reports/latest.json"))
    parser.add_argument("--skip-generation", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    report = run_evaluation(
        args.dataset,
        args.documents,
        args.model,
        args.output,
        skip_generation=args.skip_generation,
    )
    print(json.dumps(report["retrieval_summary"], ensure_ascii=False, indent=2))
    if report["generation_summary"]:
        print(json.dumps(report["generation_summary"], ensure_ascii=False, indent=2))
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
