"""FastAPI application entry point."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.api import router
from app.config import get_settings
from app.services import get_vector_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    # Startup
    settings = get_settings()
    settings.ensure_directories()
    
    # Load vector store from disk
    vector_store = get_vector_store()
    loaded = await vector_store.load()
    
    if loaded:
        print(f"✓ Loaded vector store with {vector_store.get_document_count()} documents")
    else:
        print("✓ Initialized new vector store")
    
    yield
    
    # Shutdown
    print("✓ Shutting down RAG engine")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Production-grade RAG Answering Engine with FastAPI, FAISS, and LangChain/LangGraph",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )
    
    # Configure CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Include API routes
    app.include_router(router, prefix="/api")
    
    # Static files directory
    static_dir = Path(__file__).parent.parent / "static"
    
    # Mount static files
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
    
    @app.get("/")
    async def root():
        """Serve the frontend HTML page."""
        return FileResponse(static_dir / "index.html")
    
    return app


# Create app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
