from pathlib import Path
import chromadb  # type: ignore
from chromadb.utils import embedding_functions  # type: ignore

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "db_simple"
DOC_PATH = ROOT_DIR / "docs" / "company_policy.txt"

# 1. Setup ChromaDB (Persistent saves to disk)
client = chromadb.PersistentClient(path=str(DB_PATH))

# 2. Default Embedding Function (Sentence Transformers)
ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# 3. Create Collection (The "Table")
collection = client.get_or_create_collection(name="policy", embedding_function=ef)  # type: ignore

# 4. Read and Chunk Data
with open(DOC_PATH, "r", encoding="utf-8") as f:
    # Split by lines to create separate facts
    documents = [line.strip() for line in f.read().splitlines() if line.strip()]

ids = [f"id_{i}" for i in range(len(documents))]

# 5. Upsert to DB (Vectors are created automatically here!)
collection.upsert(documents=documents, ids=ids)
print(f"Simple ingestion complete! Stored {len(documents)} documents in '{DB_PATH}'.")
