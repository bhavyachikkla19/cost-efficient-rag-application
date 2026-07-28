import os
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Query
from pydantic import BaseModel, Field
from loguru import logger

from src.config import settings
from src.ingestion import process_document_idempotent
from src.vector_store import VectorStoreManager
from src.rag_pipeline import RAGPipeline

app = FastAPI(
    title="Cost-Efficient RAG API",
    description="Low-Cost Retrieval-Augmented Generation API powered by LanceDB and SHA-256 Idempotent Chunking.",
    version="1.0.0"
)

# Global instances
vector_store = VectorStoreManager()
rag_pipeline = RAGPipeline(vector_store=vector_store)


class IngestRequest(BaseModel):
    file_path: str = Field(..., description="Absolute or relative file path to PDF, HTML, or MD document")
    category: Optional[str] = Field("general", description="Category tag for metadata filtering")
    chunk_size: Optional[int] = Field(settings.DEFAULT_CHUNK_SIZE, description="Target chunk character length")
    chunk_overlap: Optional[int] = Field(settings.DEFAULT_CHUNK_OVERLAP, description="Chunk overlap character length")


class IngestResponse(BaseModel):
    status: str
    file_path: str
    total_chunks: int
    new_chunks_ingested: int
    duplicate_chunks_skipped: int
    vector_store_total: int


class QueryRequest(BaseModel):
    query: str = Field(..., description="User query text")
    top_k: Optional[int] = Field(settings.DEFAULT_TOP_K, description="Number of top chunks to retrieve")
    similarity_threshold: Optional[float] = Field(settings.SIMILARITY_THRESHOLD, description="Minimum cosine similarity score threshold")
    file_type_filter: Optional[str] = Field(None, description="Metadata filter by file_type ('pdf', 'html', 'md')")
    category_filter: Optional[str] = Field(None, description="Metadata filter by category")
    metadata_filter: Optional[Dict[str, Any]] = Field(None, description="Custom metadata filter key-value pairs")


class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: List[str]
    retrieved_chunks: List[Dict[str, Any]]
    fallback_triggered: bool
    metrics: Dict[str, Any]


@app.get("/")
def read_root():
    return {
        "service": "Cost-Efficient RAG Application",
        "vector_store": "LanceDB (Embedded)",
        "status": "online",
        "documentation": "/docs"
    }


@app.get("/health")
def health_check():
    stats = vector_store.get_stats()
    return {
        "status": "healthy",
        "vector_count": stats.get("vector_count", 0),
        "db_path": stats.get("db_path"),
        "embedding_model": stats.get("embedding_model")
    }


@app.get("/stats")
def get_stats():
    return vector_store.get_stats()


@app.post("/ingest", response_model=IngestResponse)
def ingest_document(req: IngestRequest):
    """
    Ingest document with SHA-256 idempotent deduplication.
    Already ingested chunks with matching IDs will be skipped automatically.
    """
    if not os.path.exists(req.file_path):
        raise HTTPException(status_code=404, detail=f"File not found: {req.file_path}")

    existing_ids = vector_store.get_existing_ids()
    try:
        new_records, total_chunks, skipped = process_document_idempotent(
            file_path=req.file_path,
            existing_ids=existing_ids,
            chunk_size=req.chunk_size or settings.DEFAULT_CHUNK_SIZE,
            chunk_overlap=req.chunk_overlap or settings.DEFAULT_CHUNK_OVERLAP,
            category=req.category or "general"
        )
        ingested_count = vector_store.upsert_chunks(new_records)
        total_vectors = vector_store.get_stats().get("vector_count", 0)

        return IngestResponse(
            status="success",
            file_path=req.file_path,
            total_chunks=total_chunks,
            new_chunks_ingested=ingested_count,
            duplicate_chunks_skipped=skipped,
            vector_store_total=total_vectors
        )
    except Exception as e:
        logger.error(f"Ingestion failed for file {req.file_path}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
def query_rag(req: QueryRequest):
    """
    Execute top-k RAG query with similarity thresholding and citation generation.
    """
    try:
        result = rag_pipeline.query(
            query_text=req.query,
            top_k=req.top_k or settings.DEFAULT_TOP_K,
            similarity_threshold=req.similarity_threshold or settings.SIMILARITY_THRESHOLD,
            file_type_filter=req.file_type_filter,
            category_filter=req.category_filter,
            metadata_filter=req.metadata_filter
        )
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
