
from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    Depends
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

from src.authentication.auth_routes import (
    router as auth_router,
    get_current_user
)

from src.authentication.document_access import (
    grant_document_access,
    has_document_access
)


# ----------------------------------------
# Application Configuration
# ----------------------------------------

app = FastAPI(
    title="AI Document Intelligence API",
    description=(
        "Enterprise Knowledge Assistant "
        "with Authentication and Enhanced RAG"
    ),
    version="6.0.0"
)

app.include_router(auth_router)

pipeline_lock = Lock()

MAX_FILE_SIZE = 20 * 1024 * 1024


# ----------------------------------------
# Request Models
# ----------------------------------------

class ChatMessage(BaseModel):

    role: Literal["user", "assistant"]

    content: str


class QuestionRequest(BaseModel):

    question: str

    document_id: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    history: list[ChatMessage] = Field(
        default_factory=list
    )


# ----------------------------------------
# Home Endpoint
# ----------------------------------------

@app.get("/")
def home():

    return {
        "project": (
            "AI Document Intelligence & "
            "Enterprise Knowledge Assistant"
        ),
        "version": "6.0.0",
        "status": "Running",
        "features": [
            "JWT Authentication",
            "User Registration",
            "User Login",
            "Document Access Control",
            "Enhanced RAG",
            "OCR Processing",
            "Document Caching",
            "Short Summary",
            "Detailed Summary",
            "Conversational Question Answering"
        ]
    }


# ----------------------------------------
# Health Endpoint
# ----------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "Healthy"
    }


# ----------------------------------------
# Protected PDF Upload
# ----------------------------------------

@app.post("/upload")
def upload_pdf(
    file: UploadFile = File(...),
    current_user=Depends(get_current_user)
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
        MAX_FILE_SIZE + 1
    )

    if not content:

        raise HTTPException(
            status_code=400,
            detail="PDF is empty."
        )

    if len(content) > MAX_FILE_SIZE:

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

            grant_document_access(
                current_user["id"],
                result["document_id"]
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

        print("Upload error:", error)

        raise HTTPException(
            status_code=500,
            detail="PDF processing failed."
        )


# ----------------------------------------
# Protected Question Answering
# ----------------------------------------

@app.post("/ask")
def ask_question(
    request: QuestionRequest,
    current_user=Depends(get_current_user)
):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    if not has_document_access(
        current_user["id"],
        request.document_id
    ):

        raise HTTPException(
            status_code=403,
            detail="Document access denied."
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

        print("Answer generation error:", error)

        raise HTTPException(
            status_code=500,
            detail="Answer generation failed."
        )
