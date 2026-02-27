from typing import List

from pydantic import BaseModel


class ChatRequest(BaseModel):
    session_id: str
    user_query: str


class ChatResponse(BaseModel):
    session_id: str
    assistant_message: str
    recommendations: List[str] = []


class UploadResponse(BaseModel):
    session_id: str
    filename: str
    message: str
    data_preview: str
    suggested_queries: List[str]
