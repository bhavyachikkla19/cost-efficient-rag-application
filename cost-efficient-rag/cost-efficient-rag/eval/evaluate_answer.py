import os
import sys
import json
import re
from pathlib import Path

# Ensure root directory is in sys.path
root_dir = str(Path(__file__).parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from typing import List, Dict, Any, Tuple
import numpy as np
from loguru import logger


from src.rag_pipeline import RAGPipeline, FALLBACK_RESPONSE
from src.config import settings


def compute_exact_match(predicted: str, reference: str) -> float:
    """Compute Exact Match (EM) score (0.0 or 1.0) after normalizing whitespace and punctuation."""
    def normalize(text: str) -> str:
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        return ' '.join(text.split())

    return 1.0 if normalize(predicted) == normalize(reference) else 0.0


def compute_token_f1(predicted: str, reference: str) -> float:
    """Compute Token-level F1 score between predicted and reference text."""
    def get_tokens(text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        return text.split()

    pred_tokens = get_tokens(predicted)
    ref_tokens = get_tokens(reference)

    if not pred_tokens or not ref_tokens:
        return 1.0 if pred_tokens == ref_tokens else 0.0

    common_tokens = set(pred_tokens).intersection(set(ref_tokens))
    if not common_tokens:
        return 0.0

    precision = len(common_tokens) / len(pred_tokens)
    recall = len(common_tokens) / len(ref_tokens)
    return (2 * precision * recall) / (precision + recall)


def evaluate_llm_as_judge(
    question: str,
    answer: str,
    context_chunks: List[Dict[str, Any]],
    ground_truth: str
) -> Tuple[float, float]:
    """
    LLM-as-a-Judge evaluation for Faithfulness (Groundedness) and Answer Relevance.
    Returns (faithfulness_score, relevance_score).
    """
    if answer.strip() == FALLBACK_RESPONSE:
        # Fallback answers when context is insufficient are fully faithful and relevant to invalid query
        if ground_truth.strip() == FALLBACK_RESPONSE:
            return 1.0, 1.0
        return 1.0, 0.5

    # If OpenAI API is available, call LLM judge
    if settings.is_openai_configured:
        try:
            import openai
            client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
            context_text = "\n".join([c.get("text", "") for c in context_chunks])
            judge_prompt = f"""Evaluate the QA pair for Faithfulness and Relevance.

Question: {question}
Retrieved Context: {context_text}
Generated Answer: {answer}

Provide ratings between 0.0 and 1.0 in JSON format:
{{"faithfulness": 0.95, "relevance": 0.90}}
"""
            res = client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=[{"role": "user", "content": judge_prompt}],
                temperature=0.0
            )
            raw = res.choices[0].message.content
            match = re.search(r'\{.*\}', raw, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                return float(data.get("faithfulness", 0.9)), float(data.get("relevance", 0.9))
        except Exception as e:
            logger.warning(f"LLM-as-a-Judge API call failed: {e}. Falling back to heuristic judge.")

    # Offline Heuristic Judge
    # 1. Faithfulness: verify proportion of key answer terms present in context chunks
    context_words = set(re.sub(r'[^\w\s]', '', " ".join([c.get("text", "") for c in context_chunks])).lower().split())
    answer_words = [w for w in re.sub(r'[^\w\s]', '', answer).lower().split() if len(w) > 3]

    if not answer_words:
        faithfulness = 1.0
    else:
        supported = sum(1 for w in answer_words if w in context_words)
        faithfulness = supported / len(answer_words)

    # 2. Relevance: token overlap with question and ground truth
    q_words = set(re.sub(r'[^\w\s]', '', question).lower().split())
    ref_words = set(re.sub(r'[^\w\s]', '', ground_truth).lower().split())
    a_words = set(re.sub(r'[^\w\s]', '', answer).lower().split())

    rel_q = len(a_words.intersection(q_words)) / max(1, len(q_words))
    rel_ref = len(a_words.intersection(ref_words)) / max(1, len(ref_words))
    relevance = min(1.0, (rel_q * 0.4 + rel_ref * 0.6) * 1.5)

    return float(np.clip(faithfulness, 0.0, 1.0)), float(np.clip(relevance, 0.0, 1.0))


def evaluate_answers(dataset_path: str = "data/eval_dataset.json") -> Dict[str, Any]:
    """
    Run full answer quality evaluation suite over dataset.
    """
    pipeline = RAGPipeline()
    with open(dataset_path, "r", encoding="utf-8") as f:
        eval_items = json.load(f)

    faithfulness_scores = []
    relevance_scores = []
    em_scores = []
    f1_scores = []
    eval_details = []

    for item in eval_items:
        q_text = item["question"]
        ref_answer = item["ground_truth_answer"]

        res = pipeline.query(query_text=q_text, top_k=3)
        gen_answer = res["answer"]
        chunks = res["retrieved_chunks"]

        faithfulness, relevance = evaluate_llm_as_judge(q_text, gen_answer, chunks, ref_answer)
        em = compute_exact_match(gen_answer, ref_answer)
        f1 = compute_token_f1(gen_answer, ref_answer)

        faithfulness_scores.append(faithfulness)
        relevance_scores.append(relevance)
        em_scores.append(em)
        f1_scores.append(f1)

        eval_details.append({
            "id": item["id"],
            "question": q_text,
            "ground_truth": ref_answer,
            "generated_answer": gen_answer,
            "faithfulness": faithfulness,
            "relevance": relevance,
            "exact_match": em,
            "f1_score": f1,
            "fallback_triggered": res["fallback_triggered"]
        })

    summary = {
        "dataset_size": len(eval_items),
        "mean_faithfulness": float(np.mean(faithfulness_scores)),
        "mean_relevance": float(np.mean(relevance_scores)),
        "mean_exact_match": float(np.mean(em_scores)),
        "mean_f1_score": float(np.mean(f1_scores)),
        "detailed_results": eval_details
    }
    return summary


if __name__ == "__main__":
    results = evaluate_answers()
    print("--- Answer Quality Evaluation Summary ---")
    print(f"Faithfulness: {results['mean_faithfulness']:.4f}")
    print(f"Relevance:    {results['mean_relevance']:.4f}")
    print(f"Exact Match:  {results['mean_exact_match']:.4f}")
    print(f"F1 Score:     {results['mean_f1_score']:.4f}")
