"""API routes for the RAG engine."""

import traceback
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.api.schemas import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentMetadata,
    DocumentUploadResponse,
    ErrorResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SourceChunk,
)
from app.config import get_settings
from app.core.exceptions import (
    DocumentNotFoundError,
    DocumentProcessingError,
    RAGEngineException,
)
from app.services import (
    get_document_processor,
    get_rag_pipeline,
    get_vector_store,
)

router = APIRouter()


# ============ Health Check ============


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Check the health status of the API."""
    settings = get_settings()
    vector_store = get_vector_store()
    
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        documents_indexed=vector_store.get_document_count(),
        vector_store_ready=vector_store.is_ready(),
    )


# ============ Document Endpoints ============


@router.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    responses={422: {"model": ErrorResponse}},
    tags=["Documents"],
)
async def upload_document(
    file: UploadFile = File(...),
) -> DocumentUploadResponse:
    """
    Upload a PDF or Word document for indexing.
    
    The document will be processed, chunked, and added to the vector store.
    """
    if not file.filename:
        raise HTTPException(status_code=422, detail="Filename is required")

    # Check for supported file types
    valid_extensions = (".pdf", ".docx", ".doc")
    if not file.filename.lower().endswith(valid_extensions):
        raise HTTPException(
            status_code=422, 
            detail="Supported formats: PDF, DOCX"
        )

    try:
        # Read file content
        content = await file.read()
        
        # Process document
        processor = get_document_processor()
        metadata, chunks = await processor.process_document(
            file.filename,
            content,
        )

        # Add to vector store
        vector_store = get_vector_store()
        await vector_store.add_document(metadata.to_dict(), chunks)

        return DocumentUploadResponse(
            success=True,
            message=f"Successfully indexed {len(chunks)} chunks from '{file.filename}'",
            document=DocumentMetadata(
                id=metadata.id,
                filename=metadata.filename,
                upload_time=metadata.upload_time,
                num_chunks=metadata.num_chunks,
                file_size_bytes=metadata.file_size_bytes,
            ),
        )

    except DocumentProcessingError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RAGEngineException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
    except Exception as e:
        error_msg = str(e) or repr(e)
        print(f"Upload error: {error_msg}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Upload failed: {error_msg}")


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    tags=["Documents"],
)
async def list_documents() -> DocumentListResponse:
    """List all indexed documents."""
    vector_store = get_vector_store()
    docs = vector_store.get_all_documents()
    
    documents = [
        DocumentMetadata(
            id=doc["id"],
            filename=doc["filename"],
            upload_time=doc["upload_time"],
            num_chunks=doc["num_chunks"],
            file_size_bytes=doc["file_size_bytes"],
        )
        for doc in docs
    ]
    
    return DocumentListResponse(
        documents=documents,
        total_count=len(documents),
    )


@router.delete(
    "/documents/{document_id}",
    response_model=DocumentDeleteResponse,
    responses={404: {"model": ErrorResponse}},
    tags=["Documents"],
)
async def delete_document(document_id: str) -> DocumentDeleteResponse:
    """Delete a document from the index."""
    try:
        vector_store = get_vector_store()
        docs = vector_store.documents
        
        if document_id not in docs:
            raise DocumentNotFoundError(document_id)
        
        doc_info = docs[document_id]
        
        # Remove from vector store
        await vector_store.remove_document(document_id)
        
        # Delete file if exists
        processor = get_document_processor()
        file_path = Path(doc_info.get("file_path", ""))
        if file_path.exists():
            processor.delete_document(file_path)
        
        return DocumentDeleteResponse(
            success=True,
            message=f"Document '{document_id}' deleted successfully",
            document_id=document_id,
        )
        
    except DocumentNotFoundError:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
    except RAGEngineException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)


# ============ Query Endpoints ============


@router.post(
    "/query",
    response_model=QueryResponse,
    responses={400: {"model": ErrorResponse}},
    tags=["Query"],
)
async def query_documents(request: QueryRequest) -> QueryResponse:
    """
    Query the RAG system.
    
    Ask a question and get an answer based on the indexed documents.
    If there's insufficient context, the system will indicate this.
    """
    try:
        vector_store = get_vector_store()
        
        if vector_store.get_document_count() == 0:
            return QueryResponse(
                answer="No documents have been indexed yet. Please upload some documents first.",
                sources=[],
                has_sufficient_context=False,
                query=request.query,
            )

        rag_pipeline = get_rag_pipeline()
        result = await rag_pipeline.query(
            query=request.query,
            top_k=request.top_k,
        )

        sources = [
            SourceChunk(
                document_id=s["document_id"],
                document_name=s["document_name"],
                content=s["content"],
                relevance_score=s["relevance_score"],
                page_number=s.get("page_number"),
            )
            for s in result["sources"]
        ]

        return QueryResponse(
            answer=result["answer"],
            sources=sources,
            has_sufficient_context=result["has_sufficient_context"],
            query=result["query"],
        )

    except RAGEngineException as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")
