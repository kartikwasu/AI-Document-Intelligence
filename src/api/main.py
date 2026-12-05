
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from pathlib import Path
import subprocess
import sys
import chromadb

app = FastAPI(
    title="AI Document Intelligence API",
    description="PDF processing and RAG question answering API",
    version="1.0.0"
)

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Request model for questions
class QuestionRequest(BaseModel):
    question: str

@app.get("/")
def home():
    return {
        "message": "Welcome to AI Document Intelligence API",
        "status": "Running successfully"
    }

@app.get("/health")
def health_check():
    return {
        "status": "Healthy"
    }

# Run existing document-processing scripts
def run_processing_pipeline():

    modules = [
        "src.document_processor.pdf_extractor",
        "src.document_processor.text_cleaner",
        "src.document_processor.text_chunker",
        "src.retrieval.embedding_generator"
    ]

    for module in modules:
        result = subprocess.run(
            [sys.executable, "-m", module],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"Failed while running {module}:\n{result.stderr}"
            )

    # Clear previous vectors before storing the new document
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name="document_chunks"
    )

    existing = collection.get()

    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    # Store the new embeddings
    result = subprocess.run(
        [sys.executable, "-m", "src.retrieval.vector_store"],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Vector storage failed:\n" + result.stderr
        )

    return collection.count()

# PDF upload and processing endpoint
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded PDF is empty."
        )

    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Maximum PDF size is 20 MB."
        )

    # Validate PDF content
    try:
        import pymupdf

        document = pymupdf.open(
            stream=content,
            filetype="pdf"
        )

        pages = len(document)
        document.close()

        if pages == 0:
            raise ValueError("PDF has no pages.")

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid or unreadable PDF."
        )

    # Save as the sample filename expected by the existing pipeline
    file_path = UPLOAD_DIR / "sample.pdf"
    file_path.write_bytes(content)

    try:
        total_chunks = run_processing_pipeline()

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {error}"
        )

    return {
        "message": "PDF uploaded and processed successfully!",
        "filename": "sample.pdf",
        "pages": pages,
        "total_chunks_stored": total_chunks
    }

# Question-answering endpoint
@app.post("/ask")
def ask_question(request: QuestionRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    try:
        from src.llm.rag_pipeline import generate_answer

        result = generate_answer(request.question)

        return {
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Question answering failed: {error}"
        )