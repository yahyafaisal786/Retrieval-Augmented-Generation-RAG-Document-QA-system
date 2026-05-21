import os
import shutil
import uuid
from pathlib import Path
from typing import List
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from config import get_settings
from models import (
    ChatRequest,
    ChatResponse,
    DocumentInfo,
    EvaluateRequest,
    AnswerEvaluationRequest,
)
from document_processor import DocumentProcessor
from vector_store import get_vector_store
from memory import get_memory_manager
from rag_engine import RAGEngine
from evaluation import RAGEvaluator

settings = get_settings()
processor = DocumentProcessor(
    chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP
)
vector_store = get_vector_store()
rag_engine = RAGEngine()
evaluator = RAGEvaluator()

os.makedirs(settings.UPLOAD_DIR, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Starting {settings.APP_NAME}")
    yield


app = FastAPI(title=settings.APP_NAME, version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_current_user(x_user_id: str = Header(...)):
    if not x_user_id:
        raise HTTPException(status_code=400, detail="x-user-id header required")
    return x_user_id


@app.post("/api/v1/documents/upload", response_model=DocumentInfo)
async def upload_document(
    file: UploadFile = File(...), user_id: str = Depends(get_current_user)
):
    allowed = {".pdf", ".docx", ".doc", ".txt"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Invalid file type. Allowed: {allowed}")

    doc_id = str(uuid.uuid4())
    save_path = os.path.join(settings.UPLOAD_DIR, f"{doc_id}_{file.filename}")

    try:
        with open(save_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        chunks = processor.process_and_chunk(save_path, user_id, doc_id)
        vector_store.add_documents(chunks, user_id)

        return DocumentInfo(
            document_id=doc_id,
            filename=file.filename,
            status="processed",
            chunk_count=len(chunks),
        )
    except Exception as e:
        raise HTTPException(500, f"Processing failed: {str(e)}")


@app.get("/api/v1/documents", response_model=List[DocumentInfo])
async def list_documents(user_id: str = Depends(get_current_user)):
    docs = vector_store.get_user_documents(user_id)
    return [
        DocumentInfo(
            document_id=d["document_id"],
            filename=d["source"],
            status="active",
            chunk_count=d["chunk_count"],
        )
        for d in docs
    ]


@app.delete("/api/v1/documents/{document_id}")
async def delete_document(
    document_id: str, user_id: str = Depends(get_current_user)
):
    vector_store.delete_document(user_id, document_id)
    return {"status": "deleted", "document_id": document_id}


@app.post("/api/v1/chat/ask", response_model=ChatResponse)
async def ask_question(
    request: ChatRequest, user_id: str = Depends(get_current_user)
):
    if request.user_id != user_id:
        raise HTTPException(403, "User ID mismatch")
    return rag_engine.ask(
        user_id=user_id,
        session_id=request.session_id,
        question=request.question,
        top_k=request.top_k,
    )


@app.post("/api/v1/chat/clear")
async def clear_chat(
    session_id: str = Form(...), user_id: str = Depends(get_current_user)
):
    get_memory_manager().clear(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.post("/api/v1/evaluate/retrieval")
async def evaluate_retrieval(
    request: EvaluateRequest, user_id: str = Depends(get_current_user)
):
    if request.user_id != user_id:
        raise HTTPException(403, "User ID mismatch")
    return evaluator.evaluate_retrieval(user_id, request.test_cases)


@app.post("/api/v1/evaluate/answer")
async def evaluate_answer(
    request: AnswerEvaluationRequest, user_id: str = Depends(get_current_user)
):
    return evaluator.evaluate_answer(request.question, request.answer, request.contexts)


@app.get("/health")
async def health():
    return {"status": "ok"}