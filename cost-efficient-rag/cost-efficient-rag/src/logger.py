import sys
import time
from typing import Dict, Any, Optional
from loguru import logger

# Configure Loguru logger
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level:7}</level> | <cyan>{name}:{function}:{line}</cyan> - <level>{message}</level>",
    level="INFO"
)
logger.add(
    "logs/rag_app.log",
    rotation="10 MB",
    retention="7 days",
    level="DEBUG",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} - {message}"
)

def log_query_metrics(
    query: str,
    top_k: int,
    retrieved_count: int,
    retrieval_time_ms: float,
    generation_time_ms: float,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    estimated_cost_usd: float = 0.0,
    fallback_triggered: bool = False
) -> Dict[str, Any]:
    """
    Structured logger for query metrics.
    """
    total_latency_ms = retrieval_time_ms + generation_time_ms
    metrics = {
        "query": query,
        "top_k": top_k,
        "retrieved_count": retrieved_count,
        "retrieval_time_ms": round(retrieval_time_ms, 2),
        "generation_time_ms": round(generation_time_ms, 2),
        "total_latency_ms": round(total_latency_ms, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "estimated_cost_usd": round(estimated_cost_usd, 6),
        "fallback_triggered": fallback_triggered
    }

    logger.info(
        f"Query Executed: '{query[:40]}...' | Ret: {metrics['retrieval_time_ms']}ms | "
        f"Gen: {metrics['generation_time_ms']}ms | Chunks: {retrieved_count} | "
        f"Tokens: {metrics['total_tokens']} | Cost: ${metrics['estimated_cost_usd']:.6f} | "
        f"Fallback: {fallback_triggered}"
    )
    return metrics
