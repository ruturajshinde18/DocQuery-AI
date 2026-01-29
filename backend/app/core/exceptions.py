"""Custom exceptions for the RAG engine."""


class RAGEngineException(Exception):
    """Base exception for RAG engine."""

    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class DocumentProcessingError(RAGEngineException):
    """Error during document processing."""

    def __init__(self, message: str):
        super().__init__(message, status_code=422)


class VectorStoreError(RAGEngineException):
    """Error with vector store operations."""

    def __init__(self, message: str):
        super().__init__(message, status_code=500)


class QueryError(RAGEngineException):
    """Error during query processing."""

    def __init__(self, message: str):
        super().__init__(message, status_code=400)


class DocumentNotFoundError(RAGEngineException):
    """Document not found in the system."""

    def __init__(self, doc_id: str):
        super().__init__(f"Document '{doc_id}' not found", status_code=404)


class InsufficientContextError(RAGEngineException):
    """Not enough context to answer the query."""

    def __init__(self):
        super().__init__(
            "I don't have enough context in the uploaded documents to answer this question.",
            status_code=200,
        )
