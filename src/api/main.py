
from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from pydantic import BaseModel, Field
from pathlib import Path
from threading import Lock
from typing import Literal

import pymupdf

from src.optimization.optimized_pipeline import (
    process_document
)

from src.optimization.enhanced_rag import (
    generate_enhanced_answer
)

# FastAPI configuration
app = FastAPI(
    title="AI Document Intelligence API",
    description=(
        "Enterprise Knowledge Assistant "
        "with Enhanced RAG"
    ),
    version="4.0.0"
)

pipeline_lock = Lock()

# Chat history model
class ChatMessage(BaseModel):

    role: Literal["user", "assistant"]

    content: str

# Question request model
class QuestionRequest(BaseModel):

    question: str

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    history: list[ChatMessage] = Field(
        default_factory=list
    )

# Home endpoint
@app.get("/")
def home():

    return {
        "project": (
            "AI Document Intelligence & "
            "Enterprise Knowledge Assistant"
        ),
        "version": "4.0.0",
        "status": "Running",
        "features": [
            "Optimized RAG",
            "OCR Processing",
            "Document Caching",
            "Retrieval Quality Checking",
            "Automatic Retrieval Retry",
            "Document Summarization",
            "Conversational Question Answering"
        ]
    }

# Health endpoint
@app.get("/health")
def health_check():

    return {
        "status": "Healthy"
    }

# PDF upload endpoint
@app.post("/upload")
def upload_pdf(
    file: UploadFile = File(...)
):

    if (
        not file.filename
        or Path(file.filename).suffix.lower()
        != ".pdf"
    ):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    content = file.file.read(
        20 * 1024 * 1024 + 1
    )

    if not content:

        raise HTTPException(
            status_code=400,
            detail="PDF is empty."
        )

    if len(content) > 20 * 1024 * 1024:

        raise HTTPException(
            status_code=413,
            detail="Maximum PDF size is 20 MB."
        )

    try:

        with pymupdf.open(
            stream=content,
            filetype="pdf"
        ) as document:

            if document.needs_pass:

                raise ValueError(
                    "Password-protected PDF."
                )

            pages = len(document)

            if pages == 0:

                raise ValueError(
                    "PDF has no pages."
                )

    except Exception:

        raise HTTPException(
            status_code=400,
            detail="Invalid or encrypted PDF."
        )

    try:

        with pipeline_lock:

            result = process_document(
                content
            )

        return {
            "message": (
                "Existing document reused."
                if result["cached"]
                else "PDF processed successfully."
            ),
            "filename": file.filename,
            "pages": pages,
            **result
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {error}"
        )

# Enhanced question answering endpoint
@app.post("/ask")
def ask_question(
    request: QuestionRequest
):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    try:

        history = [
            {
                "role": message.role,
                "content": message.content
            }
            for message in request.history[-6:]
        ]

        with pipeline_lock:

            result = generate_enhanced_answer(
                question=question,
                document_id=request.document_id,
                history=history
            )

        return {
            "question": question,
            "document_id": request.document_id,
            **result
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Answer generation failed: {error}"
        )