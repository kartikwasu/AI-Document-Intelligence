
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
from threading import Lock
from typing import Literal
import subprocess
import sys
import chromadb
import pymupdf


# FastAPI configuration
app = FastAPI(
    title="AI Document Intelligence API",
    description="Enterprise Knowledge Assistant with Conversational RAG",
    version="2.0.0"
)


# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

UPLOAD_DIR = BASE_DIR / "data" / "uploads"

CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

CHROMA_DIR.mkdir(parents=True, exist_ok=True)


# Prevent simultaneous processing and answering
pipeline_lock = Lock()


# Chat message model
class ChatMessage(BaseModel):

    role: Literal["user", "assistant"]

    content: str


# Question request model
class QuestionRequest(BaseModel):

    question: str

    history: list[ChatMessage] = Field(
        default_factory=list
    )


# Home endpoint
@app.get("/")
def home():

    return {
        "message": "Welcome to AI Document Intelligence API",
        "project": "Enterprise Knowledge Assistant",
        "version": "2.0.0",
        "status": "Running successfully"
    }


# Health check endpoint
@app.get("/health")
def health_check():

    return {
        "status": "Healthy",
        "message": "Backend is running successfully"
    }


# Run individual processing module
def run_module(module):

    result = subprocess.run(
        [sys.executable, "-m", module],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    if result.returncode != 0:

        raise RuntimeError(
            f"Failed while running {module}:\n"
            f"{result.stderr}\n{result.stdout}"
        )

    print(f"Completed: {module}")

    print(result.stdout)


# Document processing pipeline
def run_processing_pipeline():

    modules = [

        "src.document_processor.pdf_extractor",

        "src.document_processor.text_cleaner",

        "src.document_processor.text_chunker",

        "src.retrieval.embedding_generator"

    ]

    # Run document processing modules
    for module in modules:

        run_module(module)


    # Connect to ChromaDB
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(
        name="document_chunks"
    )


    # Remove previous document vectors
    existing = collection.get()

    if existing["ids"]:

        collection.delete(
            ids=existing["ids"]
        )


    # Store new document embeddings
    run_module(
        "src.retrieval.vector_store"
    )


    # Count stored document chunks
    total_chunks = collection.count()

    if total_chunks == 0:

        raise RuntimeError(
            "No document chunks were stored."
        )

    return total_chunks


# PDF upload endpoint
@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):

    # Validate file extension
    if (
        not file.filename
        or Path(file.filename).suffix.lower() != ".pdf"
    ):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )


    # Read uploaded file
    content = file.file.read(
        20 * 1024 * 1024 + 1
    )


    # Check empty file
    if not content:

        raise HTTPException(
            status_code=400,
            detail="Uploaded PDF is empty."
        )


    # Maximum file size: 20 MB
    if len(content) > 20 * 1024 * 1024:

        raise HTTPException(
            status_code=413,
            detail="Maximum PDF size is 20 MB."
        )


    # Validate PDF document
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
                    "PDF contains no pages."
                )

    except Exception:

        raise HTTPException(
            status_code=400,
            detail="Invalid, encrypted or unreadable PDF."
        )


    # Save and process the uploaded PDF
    with pipeline_lock:

        try:

            file_path = UPLOAD_DIR / "sample.pdf"

            file_path.write_bytes(content)

            print("PDF saved successfully.")

            total_chunks = run_processing_pipeline()

            print("Document processing completed.")

        except Exception as error:

            raise HTTPException(
                status_code=500,
                detail=f"PDF processing failed: {error}"
            )


    return {

        "message": "PDF uploaded and processed successfully!",

        "filename": file.filename,

        "pages": pages,

        "total_chunks_stored": total_chunks,

        "size_in_bytes": len(content)

    }


# Conversational question-answering endpoint
@app.post("/ask")
def ask_question(request: QuestionRequest):

    question = request.question.strip()


    # Validate question
    if not question:

        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )


    with pipeline_lock:

        try:

            # Import existing RAG functions
            from src.llm.rag_pipeline import (
                generate_answer,
                reset_chat
            )


            # Check document availability
            client = chromadb.PersistentClient(
                path=str(CHROMA_DIR)
            )

            collection = client.get_or_create_collection(
                name="document_chunks"
            )

            if collection.count() == 0:

                raise HTTPException(
                    status_code=400,
                    detail="Please upload and process a PDF first."
                )


            # Reset previous global conversation memory
            reset_chat()


            # Prepare recent conversation history
            history_text = "\n".join(

                f"{message.role}: {message.content[:2000]}"

                for message in request.history[-10:]

            )


            # Create contextual question
            if history_text:

                contextual_question = f"""
Previous conversation:

{history_text}

Current question:

{question}

Instructions:

1. Use previous conversation only to understand
   the current question.

2. Answer the current question using the
   retrieved document context.

3. Do not generate unsupported information.

4. If the answer is unavailable in the document,
   clearly mention that.
"""

            else:

                contextual_question = question


            # Generate RAG answer
            result = generate_answer(
                contextual_question
            )


            return {

                "question": question,

                "answer": result["answer"],

                "sources": result.get("sources", []),

                "history_messages_used": min(
                    len(request.history), 10
                ),

                "status": "success"

            }


        except HTTPException:

            raise


        except Exception as error:

            raise HTTPException(
                status_code=500,
                detail=f"Question answering failed: {error}"
            )
