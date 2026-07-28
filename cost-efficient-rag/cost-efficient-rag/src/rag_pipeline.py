import time
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger
import openai

from src.config import settings
from src.vector_store import VectorStoreManager
from src.logger import log_query_metrics

FALLBACK_RESPONSE = "I do not have sufficient information in the provided context to answer this question."

SYSTEM_PROMPT = """You are a precise, grounded QA assistant. Answer the user question using ONLY the facts explicitly provided in the context below.

Rules:
1. For every factual statement in your answer, cite the source using the chunk tag format: [Doc: <source_doc>, Chunk: <chunk_id>].
2. Do NOT use external knowledge or invent facts outside the context.
3. If the context does NOT contain enough information to answer the question, respond with exact string:
"I do not have sufficient information in the provided context to answer this question."

Context:
{context_block}
"""


def build_context_block(chunks: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks into formatted context block with doc_id and chunk_id."""
    formatted_items = []
    for c in chunks:
        doc_name = c.get("doc_id") or c.get("source", "unknown_doc")
        chunk_id = c.get("id", "0")
        text = c.get("text", "").strip()
        formatted_items.append(f"[Doc: {doc_name}, Chunk: {chunk_id}]\n{text}")
    return "\n\n".join(formatted_items)


class RAGPipeline:
    """
    End-to-End RAG Pipeline: Vector search, threshold check, context prompt construction, and grounded QA generation.
    """
    def __init__(self, vector_store: Optional[VectorStoreManager] = None):
        self.vector_store = vector_store or VectorStoreManager()
        self.openai_client = None

        if settings.is_openai_configured:
            try:
                self.openai_client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
                logger.info("OpenAI client initialized successfully.")
            except Exception as e:
                logger.warning(f"Could not initialize OpenAI client: {e}")

    def generate_answer(self, prompt: str, retrieved_chunks: List[Dict[str, Any]]) -> Tuple[str, int, int, float]:
        """
        Generate answer via OpenAI LLM or grounded extractive fallback generator.
        Returns (answer_text, prompt_tokens, completion_tokens, estimated_cost).
        """
        t_gen_start = time.time()

        if self.openai_client is not None:
            try:
                response = self.openai_client.chat.completions.create(
                    model=settings.OPENAI_MODEL,
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.0
                )
                answer = response.choices[0].message.content.strip()
                usage = response.usage
                p_tokens = usage.prompt_tokens if usage else 0
                c_tokens = usage.completion_tokens if usage else 0
                # Cost per 1k tokens for gpt-4o-mini: $0.00015 input, $0.0006 output
                cost = (p_tokens / 1000.0 * 0.00015) + (c_tokens / 1000.0 * 0.0006)
                return answer, p_tokens, c_tokens, cost
            except Exception as e:
                logger.warning(f"OpenAI API call failed: {e}. Switching to offline grounded extractive generator.")

        # Grounded Offline Extractive Generator fallback
        # Selects relevant sentences directly from top chunks and appends citations
        p_tokens = len(prompt.split()) * 2
        sentences = []
        citations = []
        for c in retrieved_chunks:
            doc_name = c.get("doc_id") or c.get("source", "doc")
            chunk_id = c.get("id", "0")
            chunk_text = c.get("text", "")
            first_sentence = chunk_text.split(".")[0].strip()
            if first_sentence:
                sentences.append(f"{first_sentence}.")
                citations.append(f"[Doc: {doc_name}, Chunk: {chunk_id}]")

        if sentences:
            answer = f"Based on the provided context, {sentences[0]} {' '.join(citations[:2])}"
        else:
            answer = FALLBACK_RESPONSE

        c_tokens = len(answer.split()) * 2
        return answer, p_tokens, c_tokens, 0.0

    def query(
        self,
        query_text: str,
        top_k: int = settings.DEFAULT_TOP_K,
        similarity_threshold: float = settings.SIMILARITY_THRESHOLD,
        file_type_filter: Optional[str] = None,
        category_filter: Optional[str] = None,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Execute RAG Pipeline query:
        1. Retrieve top-k chunks from vector store.
        2. Validate similarity score against threshold.
        3. If score below threshold or empty, return fallback.
        4. Else construct prompt and generate grounded answer with citations.
        """
        t_ret_start = time.time()
        chunks = self.vector_store.search(
            query=query_text,
            top_k=top_k,
            file_type_filter=file_type_filter,
            category_filter=category_filter,
            metadata_filter=metadata_filter
        )
        t_retrieval_ms = (time.time() - t_ret_start) * 1000.0

        # Check top similarity score against threshold
        max_similarity = max([c.get("similarity_score", 0.0) for c in chunks]) if chunks else 0.0
        fallback_triggered = False

        if not chunks or max_similarity < similarity_threshold:
            logger.info(f"Fallback triggered for query '{query_text}'. Max Similarity: {max_similarity:.3f} < Threshold: {similarity_threshold}")
            fallback_triggered = True
            answer = FALLBACK_RESPONSE
            t_generation_ms = 0.0
            p_tokens, c_tokens, cost = 0, len(FALLBACK_RESPONSE.split()), 0.0
        else:
            context_block = build_context_block(chunks)
            prompt = SYSTEM_PROMPT.format(context_block=context_block) + f"\nQuestion: {query_text}\nAnswer:"

            t_gen_start = time.time()
            answer, p_tokens, c_tokens, cost = self.generate_answer(prompt, chunks)
            t_generation_ms = (time.time() - t_gen_start) * 1000.0

        # Log metrics
        metrics = log_query_metrics(
            query=query_text,
            top_k=top_k,
            retrieved_count=len(chunks) if not fallback_triggered else 0,
            retrieval_time_ms=t_retrieval_ms,
            generation_time_ms=t_generation_ms,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            estimated_cost_usd=cost,
            fallback_triggered=fallback_triggered
        )

        return {
            "query": query_text,
            "answer": answer,
            "citations": [f"[Doc: {c.get('doc_id')}, Chunk: {c.get('id')}]" for c in chunks] if not fallback_triggered else [],
            "retrieved_chunks": chunks if not fallback_triggered else [],
            "fallback_triggered": fallback_triggered,
            "metrics": metrics
        }
