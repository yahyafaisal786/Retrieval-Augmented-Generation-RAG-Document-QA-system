from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class SourceCitation(BaseModel):
    document_id: str
    document_name: str
    page: Optional[int] = None
    chunk_index: Optional[int] = None
    content_preview: str = Field(..., max_length=300)

class ChatRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    top_k: int = 5

class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceCitation]
    session_id: str
    retrieved_chunks: int

class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    status: str
    chunk_count: int

class EvaluateRequest(BaseModel):
    user_id: str
    test_cases: List[Dict[str, Any]]

class AnswerEvaluationRequest(BaseModel):
    question: str
    answer: str
    contexts: List[str]