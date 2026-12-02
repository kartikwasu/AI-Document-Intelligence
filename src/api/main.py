
from fastapi import FastAPI
from datetime import datetime

# Create FastAPI application
app = FastAPI(
    title="AI Document Intelligence API",
    description="Backend API for AI-powered PDF question answering",
    version="1.0.0"
)

# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to AI Document Intelligence API",
        "project": "AI Document Intelligence & Enterprise Knowledge Assistant",
        "status": "Running successfully"
    }

# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "Healthy",
        "message": "API is working properly",
        "timestamp": datetime.now().isoformat()
    }