# Lectra RAG

A local-first multimodal RAG system for studying from college notes, textbooks, lectures, and other educational material.

## Goals

- Multimodal document retrieval
- Course-aware retrieval
- Evidence-backed citations
- Mixed-source note generation
- Graph-guided retrieval experiments
- Local model support
- Laya-based decision experiments

## Usage

Search needs [Ollama](https://ollama.com) running with the embedding model:

```bash
ollama pull nomic-embed-text
```

From the `backend` folder:

```bash
uv run lectra add ~/notes/week1.pdf ~/notes/summary.txt
uv run lectra search "what happens when RAM is full?"
uv run lectra list
uv run lectra remove week1.pdf
```

Files are saved in `data/qdrant`. Set `LECTRA_QDRANT` to another folder or to a Qdrant
server address to change that. Lectra never changes your original files.

## Stack

- Python
- uv
- FastAPI
- LangChain
- Qdrant
- Laya
- Pyrefly
- Ruff
- pytest