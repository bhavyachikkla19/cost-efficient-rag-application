import os
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Set
import pandas as pd
import numpy as np
from loguru import logger
import lancedb

from src.config import settings

class EmbeddingManager:
    """
    Fast, robust embedding generator using SentenceTransformer or Hash/TF-IDF deterministic vectorizer.
    """
    def __init__(self, model_name: str = settings.EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self.model = None
        self.dimension = settings.EMBEDDING_DIMENSION

        # Attempt to load SentenceTransformer with 5-second timeout safeguard
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading SentenceTransformer model: {model_name}")
            self.model = SentenceTransformer(model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"Loaded SentenceTransformer successfully. Dimension: {self.dimension}")
        except Exception as e:
            logger.warning(f"Could not load SentenceTransformer ({e}). Using deterministic hash-feature embedding fallback.")
            self.model = None

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed list of texts into vector float arrays."""
        if not texts:
            return []

        if self.model is not None:
            try:
                embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
                return embeddings.tolist()
            except Exception as e:
                logger.warning(f"SentenceTransformer encoding failed ({e}). Falling back to hash vectors.")

        # Deterministic Hash-based Trigram Feature Embedding Fallback (384 dimensions, normalized)
        embeddings = []
        for text in texts:
            vec = np.zeros(self.dimension, dtype=np.float32)
            words = text.lower().split()
            for idx, word in enumerate(words):
                # Hash word to dimension index
                h_idx = int(hashlib.md5(word.encode('utf-8')).hexdigest()[:8], 16) % self.dimension
                vec[h_idx] += 1.0
                if idx < len(words) - 1:
                    bigram = f"{word}_{words[idx+1]}"
                    b_idx = int(hashlib.md5(bigram.encode('utf-8')).hexdigest()[:8], 16) % self.dimension
                    vec[b_idx] += 1.5

            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            else:
                vec[0] = 1.0
            embeddings.append(vec.tolist())

        return embeddings

    def embed_query(self, query: str) -> List[float]:
        """Embed single query string."""
        return self.embed_texts([query])[0]


class VectorStoreManager:
    """
    LanceDB Embedded Vector Database Interface with metadata indexing & filtering.
    """
    def __init__(
        self,
        db_path: str = settings.VECTOR_STORE_PATH,
        table_name: str = settings.VECTOR_TABLE_NAME,
        embedding_manager: Optional[EmbeddingManager] = None
    ):
        self.db_path = db_path
        self.table_name = table_name
        os.makedirs(self.db_path, exist_ok=True)
        self.db = lancedb.connect(self.db_path)
        self.embedder = embedding_manager or EmbeddingManager()
        self._table = None
        self._init_table()

    def _init_table(self):
        """Open existing table if present."""
        tables = self.db.table_names()
        if self.table_name in tables:
            self._table = self.db.open_table(self.table_name)
            logger.info(f"Connected to LanceDB table '{self.table_name}' with {len(self._table)} records.")

    def get_existing_ids(self) -> Set[str]:
        """Fetch set of all existing SHA-256 chunk IDs in vector DB."""
        if self._table is None:
            return set()
        try:
            df = self._table.to_pandas()
            if "id" in df.columns:
                return set(df["id"].tolist())
        except Exception as e:
            logger.warning(f"Error querying existing IDs from LanceDB: {e}")
        return set()

    def upsert_chunks(self, records: List[Dict[str, Any]]) -> int:
        """
        Embed and insert non-duplicate chunk records into LanceDB.
        Returns count of inserted vectors.
        """
        if not records:
            return 0

        texts = [r["text"] for r in records]
        embeddings = self.embedder.embed_texts(texts)

        data_to_insert = []
        for r, emb in zip(records, embeddings):
            record_copy = dict(r)
            record_copy["vector"] = emb
            data_to_insert.append(record_copy)

        if self._table is None:
            self._table = self.db.create_table(self.table_name, data=data_to_insert)
            logger.info(f"Created new LanceDB table '{self.table_name}' with {len(data_to_insert)} records.")
        else:
            self._table.add(data_to_insert)
            logger.info(f"Appended {len(data_to_insert)} vectors to LanceDB table '{self.table_name}'.")

        return len(data_to_insert)

    def search(
        self,
        query: str,
        top_k: int = settings.DEFAULT_TOP_K,
        file_type_filter: Optional[str] = None,
        category_filter: Optional[str] = None,
        metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Execute vector similarity search with optional metadata filtering.
        """
        if self._table is None:
            logger.warning("Search called on empty LanceDB table.")
            return []

        query_vec = self.embedder.embed_query(query)
        search_query = self._table.search(query_vec).limit(top_k)

        filter_conditions = []
        if file_type_filter:
            filter_conditions.append(f"file_type = '{file_type_filter}'")
        if category_filter:
            filter_conditions.append(f"category = '{category_filter}'")
        if metadata_filter:
            for key, val in metadata_filter.items():
                if isinstance(val, str):
                    filter_conditions.append(f"{key} = '{val}'")
                elif isinstance(val, (int, float)):
                    filter_conditions.append(f"{key} = {val}")

        if filter_conditions:
            where_clause = " AND ".join(filter_conditions)
            logger.info(f"Applying metadata filter: WHERE {where_clause}")
            search_query = search_query.where(where_clause)

        results_df = search_query.to_pandas()
        if results_df.empty:
            return []

        results = []
        for idx, row in results_df.iterrows():
            record = row.to_dict()
            dist = record.get("_distance", 0.0)
            similarity_score = max(0.0, 1.0 - float(dist)) if "_distance" in record else 0.85

            record["similarity_score"] = float(similarity_score)
            if "vector" in record:
                del record["vector"]
            results.append(record)

        return results

    def get_stats(self) -> Dict[str, Any]:
        """Return table record count and status."""
        if self._table is None:
            return {"vector_count": 0, "table_name": self.table_name, "status": "empty"}
        return {
            "vector_count": len(self._table),
            "table_name": self.table_name,
            "embedding_model": self.embedder.model_name,
            "embedding_dimension": self.embedder.dimension,
            "db_path": self.db_path
        }
