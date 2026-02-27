import io
import json
import logging
import uuid

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from langchain_core.prompts import ChatPromptTemplate

from api.models import UploadResponse
from core.config import llm
from core.session_manager import create_session

logger = logging.getLogger(__name__)
router = APIRouter()

_SUGGESTION_PROMPT = ChatPromptTemplate.from_template(
    "Based on these column names and data preview, suggest three concise, relevant natural language questions "
    "a user might ask to start a machine learning task. "
    "For example: 'Predict the top speed based on other features' or 'Classify the battery type'. "
    "You MUST respond with a valid JSON object with a single key 'queries' containing a list of exactly 3 "
    "question strings. Do NOT include any introductory text, explanations, or markdown. Only the JSON object.\n\n"
    "Columns: {columns}\nPreview:\n{preview}\n\nJSON Output:"
)


@router.post("/upload", response_model=UploadResponse)
async def upload_dataset(file: UploadFile = File(...)):
    """Accepts a CSV file, starts a new session, and returns suggested ML queries."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a CSV file.")

    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
        session_id = str(uuid.uuid4())
        create_session(session_id, data=df)

        response = (_SUGGESTION_PROMPT | llm).invoke(
            {"columns": list(df.columns), "preview": df.head(2).to_string()}
        )
        suggested_queries = json.loads(response.content).get("queries", [])

        logger.info("New session %s created for file '%s'", session_id, file.filename)
        return UploadResponse(
            session_id=session_id,
            filename=file.filename,
            message=f"✅ Dataset '{file.filename}' loaded successfully! Shape: {df.shape}.",
            data_preview=df.head().to_string(),
            suggested_queries=suggested_queries,
        )
    except Exception as exc:
        logger.error("Failed to process uploaded file: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to process file: {exc}") from exc
