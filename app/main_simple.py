from pathlib import Path
import chromadb  # type: ignore
from chromadb.utils import embedding_functions  # type: ignore
import gradio as gr  # type: ignore
import requests

DB_PATH = Path(__file__).resolve().parent.parent / "db_simple"

client = chromadb.PersistentClient(path=str(DB_PATH))
ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
collection = client.get_collection(name="policy", embedding_function=ef)  # type: ignore


def query_simple(question: str):
    # 1. Retrieve: Find the 1 most similar document (Cosine Similarity Search)
    results = collection.query(query_texts=[question], n_results=1)
    context = results["documents"][0][0]  # type: ignore

    # 2. Augment: Create the prompt
    prompt = f"Context: {context}\n\nQuestion: {question}\nAnswer:"

    # 3. Generate: Ask Ollama (using Gemma 3)
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "gemma3:4b", "prompt": prompt, "stream": False},
        timeout=120,
    )
    response.raise_for_status()
    return response.json().get("response", "Error"), context


gui = gr.Interface(
    fn=query_simple,
    inputs=gr.Textbox(label="Question", placeholder="What is the coffee machine code?"),
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Context Used")],
    title="Simple RAG",
    description="Ask a question about company policy. Uses all-MiniLM-L6-v2 embeddings and Ollama (gemma3:4b).",
)

if __name__ == "__main__":
    gui.launch(server_name="127.0.0.1", server_port=8000)
