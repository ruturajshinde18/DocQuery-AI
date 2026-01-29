"""Document processing service for PDF and Word file ingestion using LangChain."""

import hashlib
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.core.exceptions import DocumentProcessingError


class DocumentChunk:
    """Represents a chunk of document text with metadata."""

    def __init__(
        self,
        content: str,
        document_id: str,
        document_name: str,
        chunk_index: int,
        page_number: int | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self.content = content
        self.document_id = document_id
        self.document_name = document_name
        self.chunk_index = chunk_index
        self.page_number = page_number
        self.metadata = metadata or {}

    def to_dict(self) -> dict[str, Any]:
        """Convert chunk to dictionary for storage."""
        return {
            "content": self.content,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "chunk_index": self.chunk_index,
            "page_number": self.page_number,
            "metadata": self.metadata,
        }


class DocumentMetadata:
    """Metadata for a processed document."""

    def __init__(
        self,
        doc_id: str,
        filename: str,
        file_path: Path,
        upload_time: datetime,
        num_chunks: int,
        file_size_bytes: int,
    ):
        self.id = doc_id
        self.filename = filename
        self.file_path = file_path
        self.upload_time = upload_time
        self.num_chunks = num_chunks
        self.file_size_bytes = file_size_bytes

    def to_dict(self) -> dict[str, Any]:
        """Convert metadata to dictionary."""
        return {
            "id": self.id,
            "filename": self.filename,
            "file_path": str(self.file_path),
            "upload_time": self.upload_time.isoformat(),
            "num_chunks": self.num_chunks,
            "file_size_bytes": self.file_size_bytes,
        }


# Supported file extensions
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc"}


class DocumentProcessor:
    """Handles PDF and Word document processing using LangChain."""

    def __init__(self):
        self.settings = get_settings()
        self.settings.ensure_directories()
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def generate_document_id(self, filename: str, content: bytes) -> str:
        """Generate a unique document ID based on filename and content hash."""
        content_hash = hashlib.md5(content).hexdigest()[:8]
        return f"{content_hash}"

    async def save_document(self, filename: str, content: bytes) -> Path:
        """Save uploaded document to storage."""
        doc_id = self.generate_document_id(filename, content)
        safe_filename = f"{doc_id}_{filename}"
        file_path = self.settings.documents_path / safe_filename

        with open(file_path, "wb") as f:
            f.write(content)

        return file_path

    def get_file_extension(self, filename: str) -> str:
        """Get lowercase file extension."""
        return Path(filename).suffix.lower()

    def load_document(self, file_path: Path) -> list[tuple[int | None, str]]:
        """
        Load document using LangChain loaders.
        
        Returns list of (page_number, text) tuples.
        """
        extension = file_path.suffix.lower()
        
        try:
            if extension == ".pdf":
                loader = PyPDFLoader(str(file_path))
                documents = loader.load()
                
                pages = []
                for doc in documents:
                    text = doc.page_content.strip()
                    if text:
                        page_num = doc.metadata.get("page", 0) + 1
                        pages.append((page_num, text))
                
                if not pages:
                    raise DocumentProcessingError(
                        "No text content could be extracted from the PDF"
                    )
                return pages

            elif extension in {".docx", ".doc"}:
                loader = Docx2txtLoader(str(file_path))
                documents = loader.load()
                
                pages = []
                for doc in documents:
                    text = doc.page_content.strip()
                    if text:
                        # Word docs don't have page numbers in simple extraction
                        pages.append((None, text))
                
                if not pages:
                    raise DocumentProcessingError(
                        "No text content could be extracted from the Word document"
                    )
                return pages

            else:
                raise DocumentProcessingError(
                    f"Unsupported file type: {extension}. Supported: PDF, DOCX"
                )

        except DocumentProcessingError:
            raise
        except Exception as e:
            raise DocumentProcessingError(f"Failed to read document: {str(e)}")

    async def process_document(
        self,
        filename: str,
        content: bytes,
    ) -> tuple[DocumentMetadata, list[DocumentChunk]]:
        """
        Process an uploaded document (PDF or Word).
        
        Returns document metadata and list of chunks.
        """
        # Validate file size
        file_size = len(content)
        max_size = self.settings.max_file_size_mb * 1024 * 1024
        if file_size > max_size:
            raise DocumentProcessingError(
                f"File size exceeds maximum of {self.settings.max_file_size_mb}MB"
            )

        # Validate file type
        extension = self.get_file_extension(filename)
        if extension not in SUPPORTED_EXTENSIONS:
            raise DocumentProcessingError(
                f"Unsupported file type. Supported formats: PDF, DOCX"
            )

        # Save document
        file_path = await self.save_document(filename, content)
        doc_id = self.generate_document_id(filename, content)

        # Load and extract text using LangChain
        pages = self.load_document(file_path)

        # Create chunks using LangChain text splitter
        chunks: list[DocumentChunk] = []
        chunk_index = 0

        for page_num, page_text in pages:
            # Split the page text into chunks
            text_chunks = self.text_splitter.split_text(page_text)
            
            for chunk_text in text_chunks:
                chunk = DocumentChunk(
                    content=chunk_text,
                    document_id=doc_id,
                    document_name=filename,
                    chunk_index=chunk_index,
                    page_number=page_num,
                )
                chunks.append(chunk)
                chunk_index += 1

        # Create metadata
        metadata = DocumentMetadata(
            doc_id=doc_id,
            filename=filename,
            file_path=file_path,
            upload_time=datetime.utcnow(),
            num_chunks=len(chunks),
            file_size_bytes=file_size,
        )

        return metadata, chunks

    def delete_document(self, file_path: Path) -> bool:
        """Delete a document file from storage."""
        try:
            if file_path.exists():
                file_path.unlink()
                return True
            return False
        except Exception:
            return False


# Global processor instance
_processor: DocumentProcessor | None = None


def get_document_processor() -> DocumentProcessor:
    """Get or create document processor instance."""
    global _processor
    if _processor is None:
        _processor = DocumentProcessor()
    return _processor
