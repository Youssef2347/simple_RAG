from pathlib import Path
import chromadb  # type: ignore
from chromadb.utils import embedding_functions  # type: ignore
import gradio as gr  # type: ignore
import requests

DB_PATH = Path(__file__).resolve().parent.parent / "db_advanced"
client = chromadb.PersistentClient(path=str(DB_PATH))

# Must use EXACT same embedding setup as ingestion
ef = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text",
    url="http://localhost:11434/api/embeddings",
)
collection = client.get_collection(name="frankenstein", embedding_function=ef)  # type: ignore


def query_advanced(question: str):
    # 1. Retrieve top 3 chunks
    results = collection.query(query_texts=[question], n_results=3)
    context = "\n\n".join(results["documents"][0])  # type: ignore

    # 2. Augment with guardrail prompt
    prompt = f"Using ONLY this context:\n{context}\n\nAnswer: {question}"

    # 3. Generate using Gemma 3
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "gemma3:4b", "prompt": prompt, "stream": False},
        timeout=120,
    )
    response.raise_for_status()
    return response.json().get("response", "Error"), context


gui = gr.Interface(
    fn=query_advanced,
    inputs=gr.Textbox(label="Question", placeholder="Who created the monster?"),
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Context Used", lines=25)],
    title="Frankenstein RAG",
    description="Ask a question about Frankenstein. Uses Ollama for Embeddings (nomic-embed-text) and Generation (gemma3:4b).",
)

if __name__ == "__main__":
    gui.launch(server_name="127.0.0.1", server_port=8001)
