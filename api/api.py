from contextlib import asynccontextmanager
from typing import List, Optional
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from main import DocumentPipeline
from rag.llm_service import Message
from config import settings 

logger = logging.getLogger(__name__)

class QueryRequest(BaseModel):
    query: str
    namespace: str = "documentos_principais"
    top_k: int = 5
    history: Optional[List[Message]] = None

class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]

class IngestRequest(BaseModel):
    namespace: str = "documentos_principais"
    force_reingest: bool = False

class IngestResponse(BaseModel):
    message: str
    stats: dict

class ClearRequest(BaseModel):
    namespace: str

pipeline: Optional[DocumentPipeline] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    logger.info("Starting up — loading pipeline...")
    pipeline = DocumentPipeline(force_reingest=False)
    logger.info("Pipeline ready.")
    yield
    logger.info("Shutting down.")

app = FastAPI(
    title="Corporate Chatbot API",
    description="RAG-powered document Q&A API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    """Simple liveness probe."""
    return {
        "status": "ok", 
        "pipeline_ready": pipeline is not None
    }

@app.get("/stats")
def get_stats():
    """Return vector store statistics."""
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return pipeline.get_stats()

@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """
    Ask a question against the indexed documents.

    - **query**: The question text
    - **namespace**: ChromaDB namespace to search (default: documentos_principais)
    - **top_k**: Number of document chunks to retrieve (default: 5)
    - **history**: Optional list of previous turns for multi-turn conversations
    """
    if not pipeline:
        raise HTTPException(
            status_code=503, 
            detail="Pipeline not initialized"
        )

    if not request.query.strip():
        raise HTTPException(
            status_code=400, 
            detail="Query cannot be empty"
        )

    try:
        result = pipeline.query_with_llm(
            query=request.query,
            namespace=request.namespace,
            top_k=request.top_k,
            history=request.history,
        )
        return QueryResponse(
            answer=result["answer"], 
            sources=result["sources"]
        )

    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest):
    """
    Trigger document ingestion from the configured docs directory.

    - **namespace**: Target namespace
    - **force_reingest**: Re-process even already-indexed documents
    """
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        ingest_pipeline = pipeline
        if request.force_reingest:
            ingest_pipeline = DocumentPipeline(force_reingest=True)

        stats = ingest_pipeline.process_local_directory(
            directory=settings.DOCS_DIR,
            namespace=request.namespace,
        )

        return IngestResponse(
            message="Ingestion complete",
            stats=stats,
        )

    except Exception as e:
        logger.error(f"Ingestion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/namespace")
def clear_namespace(request: ClearRequest):
    """Remove all vectors from a namespace."""
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        pipeline.clear_namespace(request.namespace)
        return {"message": f"Namespace '{request.namespace}' cleared"}
    except Exception as e:
        logger.error(f"Clear namespace error: {e}")
        raise HTTPException(status_code=500, detail=str(e))