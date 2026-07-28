import json
import os
import sys
import time
from pathlib import Path

# Ensure root directory is in sys.path
root_dir = str(Path(__file__).parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from loguru import logger

from eval.evaluate_retrieval import evaluate_retrieval
from eval.evaluate_answer import evaluate_answers
from eval.cost_analysis import run_cost_analysis, generate_cost_benchmark_markdown



def main():
    logger.info("===========================================")
    logger.info(" Starting Full RAG Evaluation Harness Suite ")
    logger.info("===========================================")

    t0 = time.time()

    # Layer 1: Retrieval Metrics
    logger.info("Executing Layer 1: Retrieval Metrics Evaluation...")
    retrieval_results = evaluate_retrieval(dataset_path="data/eval_dataset.json")

    # Layer 2: Answer Quality Metrics
    logger.info("Executing Layer 2: Answer Quality & Groundedness Evaluation...")
    answer_results = evaluate_answers(dataset_path="data/eval_dataset.json")

    # Layer 3: Cost Analysis
    logger.info("Executing Layer 3: Infrastructure Cost Analysis...")
    cost_results = run_cost_analysis()
    md_benchmark = generate_cost_benchmark_markdown(cost_results)

    total_eval_time = round(time.time() - t0, 2)

    # Master Consolidated Output
    combined_results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_eval_duration_sec": total_eval_time,
        "retrieval_metrics": retrieval_results,
        "answer_quality_metrics": {
            "dataset_size": answer_results["dataset_size"],
            "mean_faithfulness": round(answer_results["mean_faithfulness"], 4),
            "mean_relevance": round(answer_results["mean_relevance"], 4),
            "mean_exact_match": round(answer_results["mean_exact_match"], 4),
            "mean_f1_score": round(answer_results["mean_f1_score"], 4),
            "sample_details": answer_results["detailed_results"][:3]
        },
        "cost_analysis": cost_results
    }

    os.makedirs("results", exist_ok=True)
    with open("results/eval_results.json", "w", encoding="utf-8") as f:
        json.dump(combined_results, f, indent=2)

    with open("results/cost_benchmark_table.md", "w", encoding="utf-8") as f:
        f.write(md_benchmark)

    logger.info(f"Evaluation complete in {total_eval_time}s.")
    logger.info("Results saved to 'results/eval_results.json' and 'results/cost_benchmark_table.md'.")

    print("\n================ EVALUATION SUMMARY ================")
    print(f"Retrieval Recall@3:     {retrieval_results['metrics_by_k']['k=3']['recall']:.4f}")
    print(f"Retrieval Hit Rate@3:   {retrieval_results['metrics_by_k']['k=3']['hit_rate']:.4f}")
    print(f"Retrieval MRR:          {retrieval_results['mean_mrr']:.4f}")
    print(f"Retrieval nDCG@3:       {retrieval_results['metrics_by_k']['k=3']['ndcg']:.4f}")
    print(f"Context Precision@3:    {retrieval_results['metrics_by_k']['k=3']['context_precision']:.4f}")
    print(f"Query Latency (p50):    {retrieval_results['latency_p50_ms']:.2f} ms")
    print(f"Query Latency (p95):    {retrieval_results['latency_p95_ms']:.2f} ms")
    print("---------------------------------------------------")
    print(f"Answer Faithfulness:    {answer_results['mean_faithfulness']:.4f}")
    print(f"Answer Relevance:       {answer_results['mean_relevance']:.4f}")
    print(f"Exact Match (EM):       {answer_results['mean_exact_match']:.4f}")
    print(f"Token F1 Score:         {answer_results['mean_f1_score']:.4f}")
    print("===================================================\n")


if __name__ == "__main__":
    main()
