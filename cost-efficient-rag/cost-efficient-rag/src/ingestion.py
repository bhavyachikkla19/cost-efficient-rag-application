import os
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Set, Tuple, Optional
from bs4 import BeautifulSoup
from pypdf import PdfReader
import markdown
from loguru import logger


def generate_chunk_id(source_path: str, chunk_index: int, text: str) -> str:
    """
    Generate a deterministic unique SHA-256 hash ID for a text chunk.
    Formula: SHA256(normalized_source_path_chunk_index_text)
    """
    clean_path = str(Path(source_path).as_posix())
    raw_identifier = f"{clean_path}_{chunk_index}_{text}"
    return hashlib.sha256(raw_identifier.encode("utf-8")).hexdigest()


def load_document(file_path: str) -> Tuple[str, str]:
    """
    Extract raw text from PDF, HTML, or Markdown/Text files based on extension.
    Returns (extracted_text, file_type).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found at path: {file_path}")

    ext = path.suffix.lower()

    if ext == ".pdf":
        reader = PdfReader(file_path)
        text_pages = []
        for idx, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            if page_text.strip():
                text_pages.append(page_text)
        return "\n\n".join(text_pages), "pdf"

    elif ext in [".html", ".htm"]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
            # Remove scripts and styling elements
            for script in soup(["script", "style", "nav", "footer"]):
                script.extract()
            text = soup.get_text(separator="\n")
            # Clean empty whitespace lines
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase for line in lines for phrase in line.split("  "))
            return "\n".join(chunk for chunk in chunks if chunk), "html"

    elif ext in [".md", ".markdown", ".txt"]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
            # If markdown, parse to HTML then extract plain text if needed, or keep raw structure
            return content, "md"

    else:
        raise ValueError(f"Unsupported file extension '{ext}' for file: {file_path}")


def recursive_character_chunking(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    separators: Optional[List[str]] = None
) -> List[str]:
    """
    Recursive character text splitter splitting on paragraph/sentence/word boundaries.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]

    if not text or len(text) <= chunk_size:
        return [text.strip()] if text and text.strip() else []

    # Find the highest priority separator present in the text
    chosen_sep = separators[-1]
    for sep in separators:
        if sep in text:
            chosen_sep = sep
            break

    splits = text.split(chosen_sep) if chosen_sep != "" else list(text)

    chunks: List[str] = []
    current_chunk = ""

    for split in splits:
        item = split + (chosen_sep if chosen_sep != "" else "")
        if len(current_chunk) + len(item) <= chunk_size:
            current_chunk += item
        else:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            # Start new chunk with overlap
            overlap_start = max(0, len(current_chunk) - chunk_overlap)
            current_chunk = current_chunk[overlap_start:] + item

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


def process_document_idempotent(
    file_path: str,
    existing_ids: Set[str],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    category: str = "general"
) -> Tuple[List[Dict[str, Any]], int, int]:
    """
    Load document, perform recursive chunking, compute SHA-256 IDs,
    and filter out already ingested chunks.

    Returns (new_records, total_chunks_generated, duplicate_chunks_skipped)
    """
    text, file_type = load_document(file_path)
    raw_chunks = recursive_character_chunking(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    source_path = str(Path(file_path).as_posix())
    new_records: List[Dict[str, Any]] = []
    skipped_count = 0

    for idx, chunk_text in enumerate(raw_chunks):
        chunk_id = generate_chunk_id(source_path, idx, chunk_text)

        if chunk_id in existing_ids:
            skipped_count += 1
            continue

        record = {
            "id": chunk_id,
            "text": chunk_text,
            "source": source_path,
            "doc_id": Path(file_path).name,
            "chunk_index": idx,
            "file_type": file_type,
            "category": category,
            "char_count": len(chunk_text)
        }
        new_records.append(record)

    total_chunks = len(raw_chunks)
    logger.info(
        f"Processed '{Path(file_path).name}': Generated {total_chunks} chunks, "
        f"New: {len(new_records)}, Skipped (Duplicates): {skipped_count}"
    )

    return new_records, total_chunks, skipped_count
