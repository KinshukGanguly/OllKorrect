# OllKorrect (OK) — Ollama-Based Self-Correcting RAG System

A fully local, free-to-run Retrieval-Augmented Generation (RAG) system built with LangGraph and Ollama. It automatically detects poor retrieval quality and rewrites queries to correct itself — no API key or cloud costs required.

---

## How It Works

```
User Question
     ↓
  [Agent] — decides whether to retrieve or answer directly
     ↓
  [Retrieve] — searches FAISS vector store for relevant chunks
     ↓
  [Grade] — LLM checks if retrieved docs are actually relevant
     ↓
 relevant?
  YES → [Generate] → Final Answer
  NO  → [Rewrite] → back to [Agent] with improved query
```


## Project Structure

```
OllKorrect/
├── src/
│   ├── config/
│   │   ├── __init__.py        # Exports get_llm, get_embeddings
│   │   ├── settings.py        # Reads model config from .env
│   │   └── ollama.py          # Ollama LLM and embeddings setup
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── nodes.py           # Agent, rewrite, generate nodes
│   │   ├── edges.py           # Document grader and routing logic
│   │   └── graph.py           # LangGraph state machine
│   ├── retriever.py           # FAISS ingestion and retriever tool
│   ├── main.py                # Entry point
│   └── setup_ollama.py        # Auto-pulls required Ollama models
├── .env                       # Model configuration
├── requirements.txt
```

---

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/download) installed on your system

---

## Setup

### 1. Install Ollama

Download and install [ollama.com/download](https://ollama.com/download).

Verify installation (open a **new** terminal after installing):
```bash
ollama --version
```

Ollama starts automatically on Windows after installation. You can verify it's running with:
```bash
ollama list
```

### 2. Clone the repo and create a virtual environment

```bash
# Create virtual environment
python -m venv venv

# Activate — Windows
venv\Scripts\activate

OR

# Activate — Mac/Linux
source venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment

Create a `.env` file in the root `OllKorrect/` folder and put default values or your chosen models:
```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_LLM_MODEL=llama3.2
OLLAMA_EMBED_MODEL=nomic-embed-text
```


### 5. Pull Ollama models

Run the setup script — it reads your `.env` 
```bash
cd src
python setup_ollama.py
```


## Running the System

Running from the **root** `OllKorrect/` folder, not from inside `src/`:

```bash
cd OllKorrect
python -m src.main
```

---

## Adding Your Own URLs

Edit the `urls` list in `src/main.py`:
```python
urls = [
    "https://your-site.com/article",
    "https://another-site.com/docs",
]
```

Re-running the app with new URLs **appends** them to the existing FAISS index — old data is not lost.

To start fresh, delete the `faiss_index/` folder:
```bash
# Windows
rmdir /s /q faiss_index

# Mac/Linux
rm -rf faiss_index
```

---

## Switching Models

Change models anytime by updating `.env`:
```env
OLLAMA_LLM_MODEL=llama3.1
OLLAMA_EMBED_MODEL=nomic-embed-text
```

Then pull the new model:
```bash
python src/setup_ollama.py
```

Available models: [ollama.com/library](https://ollama.com/library)

---

## Freeing Up Disk Space

To remove models from your machine:
```bash
ollama rm llama3.2
ollama rm nomic-embed-text
```

To reinstall them later, just run `setup_ollama.py` again.

---


