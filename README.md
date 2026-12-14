# Simple & Advanced RAG with ChromaDB and Ollama

Retrieval-Augmented Generation (RAG) lab using **ChromaDB**, **Ollama**, and **Gradio**.

## Project Structure

- `docs/company_policy.txt` — Sample private policy document for the Simple RAG pipeline.
- `src/ingest_simple.py` — Embeds `docs/company_policy.txt` using `all-MiniLM-L6-v2` into `db_simple/`.
- `src/inspect_db.py` — Peeks at stored documents and sample embeddings in `db_simple/`.
- `app/main_simple.py` — Gradio UI (port `8000`) querying `db_simple/` and generating answers with Ollama (`gemma3:4b`).
- `src/ingest_advanced.py` — Downloads *Frankenstein* from Project Gutenberg, chunks it, and embeds batches using Ollama (`nomic-embed-text`) into `db_advanced/`.
- `app/main_advanced.py` — Gradio UI (port `8001`) retrieving top-3 chunks from `db_advanced/` and generating grounded answers with Ollama (`gemma3:4b`).

## Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Pull required Ollama models
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

## Running the Simple RAG

```bash
# Create the simple vector database
python src/ingest_simple.py

# Launch the Simple RAG Gradio app at http://127.0.0.1:8000
python app/main_simple.py
```

## Running the Advanced RAG (Frankenstein)

```bash
# Download and ingest the full novel (~2 mins)
python src/ingest_advanced.py

# Launch the Advanced RAG Gradio app at http://127.0.0.1:8001
python app/main_advanced.py
```
