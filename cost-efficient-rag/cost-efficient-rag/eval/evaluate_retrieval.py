import os
import sys
import json
import time
from pathlib import Path

# Ensure root directory is in sys.path
root_dir = str(Path(__file__).parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd
from loguru import logger


from src.vector_store import VectorStoreManager
from src.ingestion import process_document_idempotent


def compute_hit_rate(retrieved_ids: List[str], gold_ids: List[str], k: int) -> float:
    """Hit Rate @ k: 1.0 if at least one gold chunk is in top-k, else 0.0."""
    if not gold_ids:
        return 1.0 if not retrieved_ids else 0.0
    top_k_retrieved = set(retrieved_ids[:k])
    return 1.0 if any(gid in top_k_retrieved for gid in gold_ids) else 0.0


def compute_recall_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int) -> float:
    """Recall @ k: Proportion of gold chunks present in top-k retrieved."""
    if not gold_ids:
        return 1.0 if not retrieved_ids else 0.0
    top_k_retrieved = set(retrieved_ids[:k])
    hits = len(top_k_retrieved.intersection(set(gold_ids)))
    return hits / len(gold_ids)


def compute_mrr(retrieved_ids: List[str], gold_ids: List[str]) -> float:
    """Mean Reciprocal Rank (MRR): 1 / rank of first relevant chunk."""
    if not gold_ids:
        return 1.0 if not retrieved_ids else 0.0
    gold_set = set(gold_ids)
    for idx, r_id in enumerate(retrieved_ids):
        if r_id in gold_set:
            return 1.0 / (idx + 1)
    return 0.0


def compute_ndcg_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain @ k."""
    if not gold_ids:
        return 1.0 if not retrieved_ids else 0.0
    gold_set = set(gold_ids)

    # Binary relevance: 1 if item in gold_set, else 0
    rel = [1 if r_id in gold_set else 0 for r_id in retrieved_ids[:k]]
    if sum(rel) == 0:
        return 0.0

    dcg = sum([r / np.log2(i + 2) for i, r in enumerate(rel)])

    # Ideal DCG assumes all relevant items are ranked at the top
    ideal_rel = sorted([1] * len(gold_ids) + [0] * max(0, k - len(gold_ids)), reverse=True)[:k]
    idcg = sum([r / np.log2(i + 2) for i, r in enumerate(ideal_rel)])

    return float(dcg / idcg) if idcg > 0 else 0.0


def compute_context_precision(retrieved_ids: List[str], gold_ids: List[str], k: int) -> float:
    """Context Precision @ k: Proportion of top-k retrieved chunks that are relevant."""
    if not retrieved_ids[:k]:
        return 0.0
    gold_set = set(gold_ids)
    top_k = retrieved_ids[:k]
    relevant_count = sum(1 for r_id in top_k if r_id in gold_set)
    return relevant_count / len(top_k)


def evaluate_retrieval(
    dataset_path: str = "data/eval_dataset.json",
    top_k_values: List[int] = [1, 3, 5]
) -> Dict[str, Any]:
    """
    Run retrieval evaluation suite over benchmark evaluation dataset.
    """
    vector_store = VectorStoreManager()
    with open(dataset_path, "r", encoding="utf-8") as f:
        eval_items = json.load(f)

    # Ingest document corpus if vector store is empty
    if vector_store.get_stats().get("vector_count", 0) == 0:
        logger.info("Ingesting raw document corpus for evaluation...")
        docs_dir = Path("data/raw_documents")
        existing_ids = vector_store.get_existing_ids()
        for doc_file in docs_dir.glob("*"):
            records, _, _ = process_document_idempotent(str(doc_file), existing_ids=existing_ids)
            vector_store.upsert_chunks(records)
            existing_ids.update(r["id"] for r in records)

    # Map doc targets to chunk IDs for gold evaluation set
    all_stored_chunks = vector_store._table.to_pandas().to_dict(orient="records") if vector_store._table else []

    latencies = []
    metric_results = {f"k_{k}": {"recall": [], "hit_rate": [], "ndcg": [], "precision": []} for k in top_k_values}
    mrr_scores = []

    for item in eval_items:
        q_text = item["question"]
        target_doc = item.get("target_doc", "")

        # Determine gold chunk IDs for this question based on target_doc and keywords
        gold_chunk_ids = []
        if target_doc != "none":
            for c in all_stored_chunks:
                c_doc = c.get("doc_id", "") or c.get("source", "")
                c_text = c.get("text", "").lower()
                if target_doc.lower() in c_doc.lower():
                    # If keywords match text
                    kw_match = any(kw.lower() in c_text for kw in item.get("keywords", []))
                    if kw_match or not item.get("keywords"):
                        gold_chunk_ids.append(c["id"])

        t0 = time.time()
        retrieved_chunks = vector_store.search(query=q_text, top_k=max(top_k_values))
        t_ret_ms = (time.time() - t0) * 1000.0
        latencies.append(t_ret_ms)

        retrieved_ids = [c["id"] for c in retrieved_chunks]

        mrr_scores.append(compute_mrr(retrieved_ids, gold_chunk_ids))

        for k in top_k_values:
            metric_results[f"k_{k}"]["recall"].append(compute_recall_at_k(retrieved_ids, gold_chunk_ids, k))
            metric_results[f"k_{k}"]["hit_rate"].append(compute_hit_rate(retrieved_ids, gold_chunk_ids, k))
            metric_results[f"k_{k}"]["ndcg"].append(compute_ndcg_at_k(retrieved_ids, gold_chunk_ids, k))
            metric_results[f"k_{k}"]["precision"].append(compute_context_precision(retrieved_ids, gold_chunk_ids, k))

    # Aggregate metric summaries
    summary = {
        "dataset_size": len(eval_items),
        "mean_mrr": float(np.mean(mrr_scores)),
        "latency_p50_ms": float(np.percentile(latencies, 50)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "metrics_by_k": {}
    }

    for k in top_k_values:
        res_k = metric_results[f"k_{k}"]
        summary["metrics_by_k"][f"k={k}"] = {
            "recall": float(np.mean(res_k["recall"])),
            "hit_rate": float(np.mean(res_k["hit_rate"])),
            "ndcg": float(np.mean(res_k["ndcg"])),
            "context_precision": float(np.mean(res_k["precision"]))
        }

    return summary


if __name__ == "__main__":
    results = evaluate_retrieval()
    print("--- Retrieval Evaluation Summary ---")
    print(json.dumps(results, indent=2))
