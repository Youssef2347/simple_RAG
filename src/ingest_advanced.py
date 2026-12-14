from pathlib import Path
import uuid
import chromadb  # type: ignore
from chromadb.utils import embedding_functions  # type: ignore
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "db_advanced"

# 1. Setup ChromaDB
client = chromadb.PersistentClient(path=str(DB_PATH))

# 2. Use OLLAMA for embeddings
print("Initializing Ollama embedding function...")
ef = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text",
    url="http://localhost:11434/api/embeddings",
)
collection = client.get_or_create_collection(name="frankenstein", embedding_function=ef)  # type: ignore

# 3. Download the Book
url = "https://www.gutenberg.org/cache/epub/84/pg84.txt"
print(f"Downloading Frankenstein from {url}...")
response = requests.get(url, timeout=60)
response.raise_for_status()
text = response.text


# 4. Robust Chunking Function
def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 100) -> list[str]:
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size

        # If we are not at the end of the text, try to find a newline to break on
        if end < text_len:
            last_newline = text.rfind("\n", start, end)
            if last_newline != -1 and last_newline > start:
                end = last_newline + 1

        chunk = text[start:end].strip()
        if len(chunk) > 50:
            chunks.append(chunk)

        # Move the start pointer forward, minus overlap
        next_start = end - overlap
        start = next_start if next_start > start else end

    return chunks


# Apply the chunking
print("Chunking text...")
chunks = chunk_text(text, chunk_size=1000, overlap=50)
print(f"Split book into {len(chunks)} chunks.")

# 5. Batch Ingest
batch_size = 50
print(f"Starting ingestion of {len(chunks)} chunks...")

for i in range(0, len(chunks), batch_size):
    batch_docs = chunks[i : i + batch_size]
    batch_ids = [str(uuid.uuid4()) for _ in batch_docs]

    collection.add(documents=batch_docs, ids=batch_ids)
    print(f"Ingested batch {i} to {i + len(batch_docs)}")

print(f"Done! Advanced database saved to '{DB_PATH}'.")
