# RAG Answering Engine

## Quick Start

## Run Locally

```bash
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## API Endpoints

| Method | Endpoint | Description |

| GET | `/api/health` | Health check |
| POST | `/api/documents/upload` | Upload PDF/Word document |
| GET | `/api/documents` | List all documents |
| DELETE | `/api/documents/{id}` | Delete document |
| POST | `/api/query` | Query the RAG system |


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

## Supported File Types

- PDF (.pdf)
- Word (.docx, .doc)


