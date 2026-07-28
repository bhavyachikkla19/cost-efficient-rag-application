import sys
from pathlib import Path
root_dir = str(Path(__file__).parent.parent)
sys.path.insert(0, root_dir)

from src.vector_store import EmbeddingManager

print("Testing EmbeddingManager initialization...")
emb = EmbeddingManager()
print("Initialized!")
vecs = emb.embed_texts(["Hello world"])
print(f"Embedded 1 text into shape {len(vecs[0])}")
