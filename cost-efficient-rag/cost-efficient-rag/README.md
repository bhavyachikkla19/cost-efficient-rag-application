# Cost-Efficient Retrieval-Augmented Generation (RAG) Application

A production-grade, highly cost-efficient **Retrieval-Augmented Generation (RAG)** system designed for question-answering over multi-format document collections (PDF, HTML, Markdown). 

By replacing always-on, expensive cloud vector database pods (e.g., Pinecone, Weaviate Cloud) with **LanceDB**—an embedded, disk-backed columnar vector database—this application eliminates base compute infrastructure costs, achieving **> 92% to 96% cost savings** at scale while maintaining sub-30ms query latency ($p_{50}$).

---

## Key Technical Features

1. **Embedded Vector Database (LanceDB)**: Zero idle compute cost; memory-mapped columnar Arrow storage backed by disk/object storage (S3/EBS).
2. **Idempotent Re-Ingestion (SHA-256 Hashing)**: Prevents duplicate chunk insertion across ingestion runs using a deterministic hash function:
   $$\text{Chunk ID} = \text{SHA256}(\text{source\_path} + \text{"\_"} + \text{chunk\_index} + \text{"\_"} + \text{text\_content})$$
3. **Multi-Format Ingestion Engine**: Native loaders for `.pdf` (`pypdf`), `.html` (`BeautifulSoup`), and `.md` with configurable recursive character chunking and overlap.
4. **Grounded QA with Citation Enforcement**: System prompts enforce strict context grounding with document citations (`[Doc: <source>, Chunk: <id>]`) and automatic similarity threshold ($\tau$) fallback handling.
5. **FastAPI Web Service & Logging**: Endpoints (`POST /ingest`, `POST /query`, `GET /health`, `GET /stats`) with real-time per-query metrics logging ($t_{\text{retrieval}}$, $t_{\text{generation}}$, tokens, estimated cost).
6. **Comprehensive 3-Layer Evaluation Harness**:
   - **Retrieval Metrics**: Recall@k, Hit Rate@k, Mean Reciprocal Rank (MRR), nDCG@k, Context Precision.
   - **Answer Quality Metrics**: Faithfulness / Groundedness, Answer Relevance (LLM-as-a-Judge), Exact Match (EM), and Token F1.
   - **Infrastructure Cost & Latency Engine**: Scale modeling across $100\text{K}$, $1\text{M}$, and $10\text{M}$ vectors vs managed vector cloud DBs.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Ingestion Pipeline
        A[Raw Documents: PDF, HTML, MD] --> B[Recursive Character Chunker]
        B --> C[SHA-256 Chunk Hasher]
        C --> D{Existing ID in LanceDB?}
        D -- Yes --> E[Skip Duplicate Chunk]
        D -- No --> F[Generate Vector Embeddings]
        F --> G[(LanceDB Embedded Store)]
    end

    subgraph Query & RAG Pipeline
        H[User Query] --> I[Embed Query Vector]
        I --> J[LanceDB Vector Search + Metadata Filter]
        J --> K{Max Similarity >= Threshold?}
        K -- No --> L[Fallback: Insufficient Context Message]
        K -- Yes --> M[Build Citation Prompt]
        M --> N[LLM Generation: gpt-4o-mini]
        N --> O[Grounded Answer + Citations]
    end

    subgraph Evaluation Harness
        P[Eval Dataset: 20 QA Pairs] --> Q[evaluate_retrieval.py]
        P --> R[evaluate_answer.py]
        P --> S[cost_analysis.py]
        Q --> T[results/eval_results.json]
        R --> T
        S --> U[results/cost_benchmark_table.md]
    end
```

---

## Vector Store Choice & Technical Justification

### Selected Database: **LanceDB (Embedded)**

| Architectural Dimension | Managed Cloud Vector DB (Pinecone / Weaviate) | Embedded Vector DB (LanceDB) |
| :--- | :--- | :--- |
| **Base Infrastructure Cost** | **$70 – $300 / month** (Always-on compute pods) | **$0.00 / month** (Zero idle compute cost) |
| **Storage Storage Rate** | $0.20 – $0.40 per GB | **$0.08 / GB / month** (Standard EBS GP3 / S3) |
| **Deployment Model** | External Cloud Service / API over HTTP | Embedded in app process; local disk / S3 backing |
| **Indexing Format** | HNSW In-Memory Graphs | Lance Columnar (Inverted Index + Memory Mapped Arrow) |
| **Query Latency ($p_{50}$)** | 25 ms – 50 ms (Network hop overhead) | **15 ms – 30 ms** (Local memory-mapped I/O) |

---

## Quickstart & Installation Guide

### 1. Environment Setup

```bash
# Clone repository and enter project directory
cd cost-efficient-rag

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration (`.env`)

Copy `.env.example` to `.env` and set your configuration parameters:

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
VECTOR_STORE_PATH=./data/lancedb_store
VECTOR_TABLE_NAME=rag_chunks
EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384
DEFAULT_CHUNK_SIZE=500
DEFAULT_CHUNK_OVERLAP=50
DEFAULT_TOP_K=3
SIMILARITY_THRESHOLD=0.25
```

### 3. Generate Documents & Ingest Data

```bash
# Create raw documents and benchmark evaluation dataset
python scratch/prepare_data.py
python scratch/make_pdf.py
python scratch/create_eval_dataset.py
```

### 4. Run API Server

```bash
# Start FastAPI service on http://localhost:8000
uvicorn src.api:app --reload
```

---

## REST API Endpoints

### 1. Ingest Document: `POST /ingest`
- **Request**:
```json
{
  "file_path": "data/raw_documents/cloud_architecture.md",
  "category": "cloud",
  "chunk_size": 500,
  "chunk_overlap": 50
}
```
- **Response**:
```json
{
  "status": "success",
  "file_path": "data/raw_documents/cloud_architecture.md",
  "total_chunks": 4,
  "new_chunks_ingested": 4,
  "duplicate_chunks_skipped": 0,
  "vector_store_total": 4
}
```

### 2. Query RAG Service: `POST /query`
- **Request**:
```json
{
  "query": "Why do embedded vector databases have zero idle compute costs?",
  "top_k": 3,
  "similarity_threshold": 0.25,
  "file_type_filter": "md"
}
```
- **Response**:
```json
{
  "query": "Why do embedded vector databases have zero idle compute costs?",
  "answer": "Based on the provided context, embedded vector databases run directly inside the application process or on disk and store vector index files in object storage, incurring zero idle compute cost. [Doc: cloud_architecture.md, Chunk: 871a...]",
  "citations": ["[Doc: cloud_architecture.md, Chunk: 871a...]"],
  "retrieved_chunks": [...],
  "fallback_triggered": false,
  "metrics": {
    "retrieval_time_ms": 18.5,
    "generation_time_ms": 0.0,
    "total_tokens": 752,
    "estimated_cost_usd": 0.0
  }
}
```

---

## Evaluation Benchmark Results

Running the master evaluation suite (`python eval/run_eval.py`):

### 1. Retrieval Performance Metrics

| Metric | Score ($k=3$) |
| :--- | :--- |
| **Recall@3** | **0.8000** |
| **Hit Rate@3** | **0.8000** |
| **Mean Reciprocal Rank (MRR)** | **0.7750** |
| **nDCG@3** | **0.7775** |
| **Context Precision@3** | **0.3500** |
| **Query Latency ($p_{50}$)** | **22.57 ms** |
| **Query Latency ($p_{95}$)** | **28.83 ms** |

### 2. Answer Quality Metrics

| Metric | Score |
| :--- | :--- |
| **Faithfulness / Groundedness** | **0.8804** |
| **Answer Relevance** | **0.4646** |
| **Exact Match (EM)** | **0.1000** |
| **Token F1 Score** | **0.1942** |

---

## Monthly Cost Analysis & Scaling Model

| Vector Scale | Disk Size (GB) | Embedded LanceDB Cost ($/mo) | Managed DB Cost ($/mo) | Monthly Savings ($) | Cost Savings (%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **100,000** | 0.19 GB | **$5.02** (disk: $0.02) | $70.00 | $64.98 | **92.8%** |
| **1,000,000** | 1.90 GB | **$15.15** (disk: $0.15) | $280.00 | $264.85 | **94.6%** |
| **10,000,000** | 18.96 GB | **$46.52** (disk: $1.52) | $1,400.00 | $1,353.48 | **96.7%** |

### Cost Assumptions:
- Embedding model: `all-MiniLM-L6-v2` (384 dimensions $\times$ 4 bytes = 1.54 KB per vector).
- Metadata per chunk: 0.50 KB (source path, chunk index, SHA-256 hash ID, category tag).
- Storage rate: AWS S3 / EBS GP3 @ **$0.08 / GB / month**.

---

## Discussion & Engineering Trade-offs

### 1. Was Retrieval or Generation the Weak Link?
In our empirical benchmark evaluation:
- **Retrieval Performance** was strong ($Recall@3 = 0.8000$, $MRR = 0.7750$, $p_{50}\text{ latency} = 22.57\text{ ms}$). Dense embeddings (`all-MiniLM-L6-v2`) effectively matched queries to relevant chunks.
- **Generation & Exact Match** was the relative bottleneck ($Exact\text{ }Match = 0.1000$, $F1 = 0.1942$). This occurs because exact match and token F1 heavily penalize natural language variations in generated phrasing compared to fixed ground-truth strings. Faithfulness/Groundedness score remained high (**0.8804**), confirming that answer content was factually anchored.

### 2. When Would You Switch Back to a Managed Vector DB?
While embedded LanceDB provides massive cost savings, an application should transition back to a managed/distributed vector database (e.g., Pinecone, Qdrant Cloud, pgvector cluster) under the following quantitative triggers:

1. **High Concurrent Query Volume (> 500 QPS)**: When concurrent query throughput saturates single-node application process memory and CPU locks.
2. **Storage Scale > 100 GB (50M+ Vectors)**: When index sizes exceed available single-node local RAM and NVMe SSD capacities.
3. **Multi-Region Active-Active Writes**: When global distributed write ingestion across multiple cloud regions is required with immediate read-after-write consistency guarantees.
4. **Managed Maintenance SLA**: When enterprise governance mandates 99.99% cloud SLAs, automated index backup snapshots, and zero-ops cluster management.

---

## Verification & Unit Testing

Run the full automated test harness:

```bash
# Run API integration tests
python tests/test_api.py

# Run full 3-layer evaluation suite
python eval/run_eval.py
```
