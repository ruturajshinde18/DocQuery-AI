# RAG Answering Engine

A production-grade document Q&A system powered by FastAPI, FAISS, LangChain, and Ollama.

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## Features

- 📄 **Document Upload** - Upload and index PDF and Word documents
- 🔍 **Semantic Search** - FAISS-powered vector similarity search
- 🤖 **RAG Pipeline** - LangGraph workflow with relevance checking
- 🚫 **Smart Refusal** - Refuses to answer when context is insufficient
- 🎨 **Modern UI** - Beautiful dark theme with glassmorphism
- 🐳 **Docker Ready** - Production-ready containerization
- 💻 **100% Local** - Runs entirely on your machine with Ollama

## Tech Stack

| Layer | Technology |
|-------|------------|
| Backend | FastAPI (Python 3.11+) |
| Vector DB | FAISS |
| Embeddings | Ollama (llama3.2) |
| LLM | Ollama (llama3.2) |
| RAG | LangChain + LangGraph |
| Frontend | Vanilla HTML/CSS/JS |
| DevOps | Docker |

## Quick Start

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.ai/) installed and running
- llama3.2 model pulled (`ollama pull llama3.2`)

### 1. Clone & Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd rag

# Create environment file
cp .env.example backend/.env
```

### 2. Run Locally

```bash
cd backend
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Access the app at **http://localhost:8000**

### 3. Run with Docker

```bash
docker-compose up --build
```

Access the app at **http://localhost:8000**

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check |
| POST | `/api/documents/upload` | Upload PDF/Word document |
| GET | `/api/documents` | List all documents |
| DELETE | `/api/documents/{id}` | Delete document |
| POST | `/api/query` | Query the RAG system |

### Example Query

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is this document about?"}'
```

## Project Structure

```
rag/
├── backend/
│   ├── app/
│   │   ├── api/           # Routes & schemas
│   │   ├── services/      # Business logic
│   │   │   ├── document.py      # PDF/Word processing
│   │   │   ├── embeddings.py    # Ollama embeddings
│   │   │   ├── vectorstore.py   # FAISS operations
│   │   │   └── rag_pipeline.py  # LangGraph RAG
│   │   └── core/          # Exceptions
│   ├── static/            # Frontend (HTML/CSS/JS)
│   ├── storage/           # Uploaded docs & index
│   ├── Dockerfile
│   └── requirements.txt
├── docker-compose.yml
├── .env.example
└── README.md
```

## Configuration

Environment variables (set in `backend/.env`):

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | http://localhost:11434 | Ollama server URL |
| `EMBEDDING_MODEL` | llama3.2 | Embedding model |
| `LLM_MODEL` | llama3.2 | Chat model |
| `CHUNK_SIZE` | 1000 | Text chunk size |
| `CHUNK_OVERLAP` | 200 | Overlap between chunks |
| `TOP_K_RESULTS` | 5 | Number of chunks to retrieve |
| `RELEVANCE_THRESHOLD` | 0.5 | Minimum relevance score |

## Supported File Types

- 📄 PDF (.pdf)
- 📝 Word (.docx, .doc)

## License

MIT License - feel free to use this project for learning or production.
