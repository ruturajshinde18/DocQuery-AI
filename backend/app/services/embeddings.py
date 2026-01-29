"""Embeddings service using Ollama."""

from langchain_ollama import OllamaEmbeddings

from app.config import get_settings


class EmbeddingsService:
    """Service for generating text embeddings using Ollama."""

    def __init__(self):
        self.settings = get_settings()
        self._embeddings: OllamaEmbeddings | None = None

    @property
    def embeddings(self) -> OllamaEmbeddings:
        """Lazy-load embeddings model."""
        if self._embeddings is None:
            self._embeddings = OllamaEmbeddings(
                model=self.settings.embedding_model,
                base_url=self.settings.ollama_base_url,
            )
        return self._embeddings

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        return await self._embed_documents_async(texts)

    async def _embed_documents_async(self, texts: list[str]) -> list[list[float]]:
        """Async wrapper for embedding documents."""
        # OllamaEmbeddings uses sync methods, wrap in async
        import asyncio
        return await asyncio.get_event_loop().run_in_executor(
            None, self.embeddings.embed_documents, texts
        )

    async def embed_query(self, query: str) -> list[float]:
        """Generate embedding for a query string."""
        import asyncio
        return await asyncio.get_event_loop().run_in_executor(
            None, self.embeddings.embed_query, query
        )


# Global embeddings service
_embeddings_service: EmbeddingsService | None = None


def get_embeddings_service() -> EmbeddingsService:
    """Get or create embeddings service instance."""
    global _embeddings_service
    if _embeddings_service is None:
        _embeddings_service = EmbeddingsService()
    return _embeddings_service
