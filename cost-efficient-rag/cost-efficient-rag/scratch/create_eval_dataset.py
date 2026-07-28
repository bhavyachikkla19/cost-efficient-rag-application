import json
import os

eval_questions = [
    {
        "id": "q1",
        "question": "What is the monthly baseline cost of a minimal managed vector database cluster?",
        "ground_truth_answer": "A baseline 1-node managed vector database cluster costs between $70 to $300 per month regardless of query activity.",
        "target_doc": "cloud_architecture.md",
        "keywords": ["managed vector database", "$70 to $300", "monthly cost"]
    },
    {
        "id": "q2",
        "question": "Why do embedded vector databases like LanceDB have zero idle compute costs?",
        "ground_truth_answer": "Embedded vector databases run directly inside the application process or on disk and store vector index files in object storage (S3/EBS), incurring zero idle compute cost.",
        "target_doc": "cloud_architecture.md",
        "keywords": ["embedded vector databases", "zero idle compute", "application process"]
    },
    {
        "id": "q3",
        "question": "How many bytes of storage does a 384-dimensional float32 vector require?",
        "ground_truth_answer": "A 384-dimensional float32 vector requires 1,536 bytes (~1.54 KB) because each float32 dimension takes 4 bytes.",
        "target_doc": "cloud_architecture.md",
        "keywords": ["384-dimensional", "1,536 bytes", "4 bytes"]
    },
    {
        "id": "q4",
        "question": "What is the total raw index size for 1,000,000 vectors including 500 bytes of metadata per chunk?",
        "ground_truth_answer": "For 1,000,000 vectors, total raw index size is approximately 2.04 GB.",
        "target_doc": "cloud_architecture.md",
        "keywords": ["1,000,000 vectors", "2.04 GB", "metadata per chunk"]
    },
    {
        "id": "q5",
        "question": "How can self-hosted embedded vector indexes achieve high availability?",
        "ground_truth_answer": "Self-hosted embedded vector indexes achieve high availability by using read-only S3 replicas or multi-AZ EBS volumes.",
        "target_doc": "cloud_architecture.md",
        "keywords": ["high availability", "read-only S3 replicas", "multi-AZ EBS"]
    },
    {
        "id": "q6",
        "question": "What are the trade-offs between small chunks and large chunks in RAG?",
        "ground_truth_answer": "Small chunks (200-500 characters) preserve granular semantic detail and precision, while large chunks (1000+ characters) provide richer background context but risk introducing noise.",
        "target_doc": "rag_best_practices.html",
        "keywords": ["small chunks", "granular semantic detail", "large chunks", "noise"]
    },
    {
        "id": "q7",
        "question": "What chunk overlap percentage is recommended to avoid losing key sentences across chunk boundaries?",
        "ground_truth_answer": "A chunk overlap of 10% to 20% (e.g., 50 characters for a 500-character chunk) is recommended.",
        "target_doc": "rag_best_practices.html",
        "keywords": ["chunk overlap", "10% to 20%", "50 characters"]
    },
    {
        "id": "q8",
        "question": "How does the ingestion pipeline ensure idempotent re-ingestion?",
        "ground_truth_answer": "It computes a deterministic SHA-256 hash from source document path, chunk index, and text content, skipping any chunk ID that already exists in LanceDB.",
        "target_doc": "rag_best_practices.html",
        "keywords": ["idempotency", "SHA-256 hash", "skips existing IDs"]
    },
    {
        "id": "q9",
        "question": "How does the grounded system prompt enforce citations and eliminate hallucinations?",
        "ground_truth_answer": "The system prompt instructs the model to generate citations using explicit chunk tags like [Doc: filename, Chunk: chunk_id] and output a standard fallback statement if context is insufficient.",
        "target_doc": "rag_best_practices.html",
        "keywords": ["citations", "chunk tags", "fallback statement"]
    },
    {
        "id": "q10",
        "question": "What is the similarity score range for cosine similarity in vector search?",
        "ground_truth_answer": "Cosine similarity ranges from -1.0 to +1.0, where 1.0 indicates identical directional orientation.",
        "target_doc": "vector_search_guide.pdf",
        "keywords": ["Cosine similarity", "-1.0 to +1.0", "directional orientation"]
    },
    {
        "id": "q11",
        "question": "What does Recall@k measure in retrieval evaluation?",
        "ground_truth_answer": "Recall@k measures the proportion of gold relevant items retrieved within the top k results.",
        "target_doc": "vector_search_guide.pdf",
        "keywords": ["Recall at k", "proportion of gold relevant items", "top k"]
    },
    {
        "id": "q12",
        "question": "What does Mean Reciprocal Rank (MRR) evaluate?",
        "ground_truth_answer": "MRR evaluates the reciprocal rank of the first relevant chunk retrieved.",
        "target_doc": "vector_search_guide.pdf",
        "keywords": ["Mean Reciprocal Rank", "reciprocal rank of the first relevant chunk"]
    },
    {
        "id": "q13",
        "question": "What is the difference between p50 and p95 latency metrics?",
        "ground_truth_answer": "p50 latency represents the median response time across user queries, whereas p95 latency tracks the 95th percentile latency bound for tail response times.",
        "target_doc": "vector_search_guide.pdf",
        "keywords": ["p50 latency", "median response time", "p95 latency", "95th percentile"]
    },
    {
        "id": "q14",
        "question": "What happens if a query has no relevant chunks above the similarity threshold?",
        "ground_truth_answer": "The system outputs the pre-defined fallback message: 'I do not have sufficient information in the provided context to answer this question.'",
        "target_doc": "rag_best_practices.html",
        "keywords": ["fallback message", "sufficient information"]
    },
    {
        "id": "q15",
        "question": "What quantum computing algorithms are used for vector retrieval in this system?",
        "ground_truth_answer": "I do not have sufficient information in the provided context to answer this question.",
        "target_doc": "none",
        "keywords": []
    },
    {
        "id": "q16",
        "question": "How does nDCG@k account for item ranking order?",
        "ground_truth_answer": "nDCG at k measures normalized discounted cumulative gain considering the rank order of relevant items.",
        "target_doc": "vector_search_guide.pdf",
        "keywords": ["nDCG at k", "normalized discounted cumulative gain", "rank order"]
    },
    {
        "id": "q17",
        "question": "What are the storage components included in each vector chunk record?",
        "ground_truth_answer": "Each chunk record includes the 384-dim vector embedding plus ~500 bytes of metadata (document path, chunk ID, tags).",
        "target_doc": "cloud_architecture.md",
        "keywords": ["vector embedding", "metadata", "document path"]
    },
    {
        "id": "q18",
        "question": "What formula is used to generate deterministic chunk IDs?",
        "ground_truth_answer": "Chunk ID = SHA256(source_path + chunk_index + text_content).",
        "target_doc": "rag_best_practices.html",
        "keywords": ["SHA256", "source_path", "chunk_index"]
    },
    {
        "id": "q19",
        "question": "What is the recommended range for chunk sizes according to RAG best practices?",
        "ground_truth_answer": "The recommended small chunk size is between 200 to 500 characters.",
        "target_doc": "rag_best_practices.html",
        "keywords": ["200-500 characters", "chunk size"]
    },
    {
        "id": "q20",
        "question": "Who won the FIFA World Cup in 1970?",
        "ground_truth_answer": "I do not have sufficient information in the provided context to answer this question.",
        "target_doc": "none",
        "keywords": []
    }
]

os.makedirs("data", exist_ok=True)
with open("data/eval_dataset.json", "w", encoding="utf-8") as f:
    json.dump(eval_questions, f, indent=2)

print(f"Created eval_dataset.json with {len(eval_questions)} benchmark questions.")
