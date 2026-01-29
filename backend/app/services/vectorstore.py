"""FAISS vector store management."""

import json
import pickle
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.config import get_settings
from app.core.exceptions import DocumentNotFoundError, VectorStoreError
from app.services.document import DocumentChunk
from app.services.embeddings import get_embeddings_service


class VectorStore:
    """FAISS-based vector store for document chunks."""

    def __init__(self):
        self.settings = get_settings()
        self.settings.ensure_directories()
        
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[dict[str, Any]] = []
        self.documents: dict[str, dict[str, Any]] = {}
        self.dimension: int = 3072  # Gemini embedding dimension
        
        self._index_path = self.settings.index_path / "faiss.index"
        self._chunks_path = self.settings.index_path / "chunks.pkl"
        self._docs_path = self.settings.index_path / "documents.json"

    def _ensure_index(self) -> None:
        """Ensure FAISS index is initialized."""
        if self.index is None:
            # Use Inner Product for cosine similarity (vectors are normalized)
            self.index = faiss.IndexFlatIP(self.dimension)

    async def add_document(
        self,
        document_metadata: dict[str, Any],
        chunks: list[DocumentChunk],
    ) -> None:
        """Add document chunks to the vector store."""
        self._ensure_index()
        
        if not chunks:
            raise VectorStoreError("No chunks to add to vector store")

        # Generate embeddings
        embeddings_service = get_embeddings_service()
        texts = [chunk.content for chunk in chunks]
        
        try:
            embeddings = await embeddings_service.embed_texts(texts)
        except Exception as e:
            raise VectorStoreError(f"Failed to generate embeddings: {str(e)}")

        # Normalize embeddings for cosine similarity
        embeddings_array = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(embeddings_array)

        # Add to index
        self.index.add(embeddings_array)

        # Store chunk metadata
        for chunk in chunks:
            self.chunks.append(chunk.to_dict())

        # Store document metadata
        doc_id = document_metadata["id"]
        self.documents[doc_id] = document_metadata

        # Persist to disk
        await self.save()

    async def remove_document(self, doc_id: str) -> None:
        """Remove a document and its chunks from the vector store."""
        if doc_id not in self.documents:
            raise DocumentNotFoundError(doc_id)

        # Find indices of chunks belonging to this document
        indices_to_remove = [
            i for i, chunk in enumerate(self.chunks)
            if chunk["document_id"] == doc_id
        ]

        if not indices_to_remove:
            del self.documents[doc_id]
            await self.save()
            return

        # Remove chunks (in reverse order to maintain indices)
        for idx in reversed(indices_to_remove):
            self.chunks.pop(idx)

        # Remove document metadata
        del self.documents[doc_id]

        # Rebuild index with remaining chunks
        await self._rebuild_index()
        await self.save()

    async def _rebuild_index(self) -> None:
        """Rebuild the FAISS index from stored chunks."""
        self.index = faiss.IndexFlatIP(self.dimension)
        
        if not self.chunks:
            return

        embeddings_service = get_embeddings_service()
        texts = [chunk["content"] for chunk in self.chunks]
        
        embeddings = await embeddings_service.embed_texts(texts)
        embeddings_array = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(embeddings_array)
        
        self.index.add(embeddings_array)

    async def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[tuple[dict[str, Any], float]]:
        """
        Search for similar chunks.
        
        Returns list of (chunk_dict, similarity_score) tuples.
        """
        self._ensure_index()
        
        if self.index.ntotal == 0:
            return []

        top_k = top_k or self.settings.top_k_results

        # Generate query embedding
        embeddings_service = get_embeddings_service()
        query_embedding = await embeddings_service.embed_query(query)
        
        # Normalize for cosine similarity
        query_array = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_array)

        # Search
        scores, indices = self.index.search(query_array, min(top_k, len(self.chunks)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))

        return results

    async def save(self) -> None:
        """Persist vector store to disk."""
        self._ensure_index()
        
        try:
            # Save FAISS index
            faiss.write_index(self.index, str(self._index_path))
            
            # Save chunks
            with open(self._chunks_path, "wb") as f:
                pickle.dump(self.chunks, f)
            
            # Save document metadata
            with open(self._docs_path, "w") as f:
                json.dump(self.documents, f, indent=2, default=str)
                
        except Exception as e:
            raise VectorStoreError(f"Failed to save vector store: {str(e)}")

    async def load(self) -> bool:
        """Load vector store from disk. Returns True if loaded successfully."""
        try:
            if not (self._index_path.exists() and 
                    self._chunks_path.exists() and 
                    self._docs_path.exists()):
                self._ensure_index()
                return False

            # Load FAISS index
            self.index = faiss.read_index(str(self._index_path))
            
            # Load chunks
            with open(self._chunks_path, "rb") as f:
                self.chunks = pickle.load(f)
            
            # Load document metadata
            with open(self._docs_path, "r") as f:
                self.documents = json.load(f)

            return True
            
        except Exception as e:
            print(f"Warning: Failed to load vector store: {e}")
            self._ensure_index()
            return False

    def get_document_count(self) -> int:
        """Get the number of indexed documents."""
        return len(self.documents)

    def get_all_documents(self) -> list[dict[str, Any]]:
        """Get all document metadata."""
        return list(self.documents.values())

    def is_ready(self) -> bool:
        """Check if vector store is initialized."""
        return self.index is not None


# Global vector store instance
_vector_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    """Get or create vector store instance."""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store
