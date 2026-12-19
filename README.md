# AI Document Intelligence & Enterprise Knowledge Assistant

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![RAG](https://img.shields.io/badge/Generative_AI-RAG-blue) ![ChromaDB](https://img.shields.io/badge/Vector_DB-ChromaDB-orange) ![SQLite](https://img.shields.io/badge/Database-SQLite-003B57) ![JWT](https://img.shields.io/badge/Authentication-JWT-purple)

## Project Overview

An AI-powered document intelligence application designed to transform PDF documents into an interactive knowledge workspace. It combines Retrieval-Augmented Generation (RAG), semantic search, OCR and large language models to support document-grounded question answering and adaptive summarization.

The application includes a Streamlit interface, FastAPI backend, persistent conversation history and JWT-based authentication with document access control.

**Project status:** Portfolio prototype; final integration and security testing required before public deployment.

## Business Problem

Organizations store valuable information in reports, research papers, manuals and other documents. Manually searching lengthy PDFs is time-consuming. This project aims to simplify information retrieval, summarize documents and support conversational exploration of document content.

## Key Features

| Module | Capabilities |
|---|---|
| Document processing | PDF extraction, OCR for scanned pages, cleaning and overlapping text chunks |
| Semantic retrieval | SentenceTransformer embeddings, ChromaDB vector storage and similarity search |
| Enhanced RAG | Context-aware question rewriting, retrieval quality evaluation and conditional retrieval retry |
| Summarization | Short Summary and Detailed Summary with adaptive single-call or Map-Reduce processing |
| Optimization | Document hashing, embedding reuse, overlap deduplication and persistent summary caching |
| Authentication | Registration, login, Argon2 password hashing, expiring JWT access tokens and logout |
| Access control | Protected upload and question-answering endpoints, document ownership checks |
| Personal workspace | User-specific chat history, saved PDFs, new chats and conversation deletion |
| User interface | PDF preview, download, conversation export, retrieved sources and response-time metrics |

## System Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Frontend]
    UI --> API[FastAPI Backend]
    API --> AUTH[JWT Authentication and Access Control]
    AUTH --> USERS[(SQLite Users and Document Access)]
    UI --> CHAT[(SQLite Conversation History)]
    AUTH --> PROC[PDF Processing and OCR]
    PROC --> CLEAN[Text Cleaning and Chunking]
    CLEAN --> EMB[SentenceTransformer Embeddings]
    EMB --> DB[(ChromaDB)]
    AUTH --> RAG[Enhanced RAG Pipeline]
    DB --> RAG
    RAG --> EVAL[Retrieval Evaluation and Retry]
    EVAL --> LLM[Groq LLM]
    RAG --> SUM[Adaptive Summarization]
    DB --> SUM
    SUM <--> CACHE[(Summary Cache)]
    SUM --> LLM
    LLM --> API
    API --> UI
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| FastAPI, Uvicorn | REST API and backend server |
| Streamlit | Interactive frontend |
| PyMuPDF, Tesseract, pytesseract | PDF extraction and OCR |
| SentenceTransformers | Semantic embeddings (`all-MiniLM-L6-v2`) |
| ChromaDB | Persistent vector database |
| LangChain, ChatGroq | LLM integration |
| Groq | LLM inference (`openai/gpt-oss-120b` in the current configuration) |
| SQLite | User accounts, document access and conversation history |
| PyJWT, pwdlib (Argon2) | Authentication and password security |
| Git and GitHub | Version control |

## Project Structure

```text
AI-Document-Intelligence/
├── .streamlit/
│   └── config.toml
├── frontend/
│   ├── app.py
│   ├── auth_ui.py
│   ├── database.py
│   └── utils.py
├── src/
│   ├── authentication/
│   │   ├── __init__.py
│   │   ├── user_database.py
│   │   ├── security.py
│   │   ├── auth_routes.py
│   │   └── document_access.py
│   ├── api/
│   │   └── main.py
│   ├── document_processor/
│   │   ├── pdf_extractor.py
│   │   ├── text_cleaner.py
│   │   └── text_chunker.py
│   ├── retrieval/
│   │   ├── embedding_generator.py
│   │   ├── vector_store.py
│   │   └── semantic_search.py
│   ├── llm/
│   │   └── rag_pipeline.py
│   └── optimization/
│       ├── optimized_pipeline.py
│       ├── enhanced_rag.py
│       └── document_summarizer.py
├── data/                       # Generated local data
├── screenshots/                # Optional application screenshots
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Application Workflow

1. Register an account or sign in using an existing account.
2. The backend verifies credentials and issues a signed JWT access token.
3. Upload a PDF (maximum 20 MB).
4. Extract text and apply OCR where necessary.
5. Clean and split text into overlapping chunks.
6. Generate embeddings and store them in ChromaDB, or reuse an existing document index.
7. Associate the document with the authenticated user.
8. Ask a question or select a summary mode.
9. For question answering, retrieve relevant passages, evaluate context and retry retrieval when necessary.
10. Generate a grounded response using the Groq LLM.
11. Display the response and available retrieved sources; save the conversation to SQLite.
12. Reopen saved conversations, preview PDFs or export chat history.

## Adaptive Document Summarization

| Short Summary | Detailed Summary |
|---|---|
| Concise overview and key points | Structured, broader document analysis |
| One LLM call on a bounded context | Single call for small documents; Map-Reduce for larger documents |
| Samples excerpts across large PDFs | Processes document text in batches |
| Lower expected latency | More processing time for long documents |

Summaries are cached using the document hash, summary mode and cache version. Repeated requests can reuse saved results without a new LLM call. Short summaries of large PDFs may omit information; detailed summaries are also lossy and should be verified against the source.

## Authentication and Access Control

- Passwords are hashed using Argon2 rather than stored in plain text.
- Signed JWT access tokens are used to authenticate protected API requests.
- Document ownership is checked before question answering and summarization.
- Conversation queries are scoped to the authenticated user's ID.
- Logout clears Streamlit session state; previously issued tokens remain valid until expiration.

## Installation and Setup

### Prerequisites

- Python 3.11 (recommended) and Anaconda or Miniconda
- Git
- Groq API key from [Groq Console](https://console.groq.com/)
- Tesseract OCR for scanned PDFs

### 1. Clone the repository

Replace `YOUR_USERNAME` with the repository owner's GitHub username.

```bash
git clone https://github.com/YOUR_USERNAME/AI-Document-Intelligence.git
cd AI-Document-Intelligence
```

### 2. Create the environment

```bash
conda create -n ai_document_env python=3.11 -y
conda activate ai_document_env
python -m pip install -r requirements.txt
```

Ensure `requirements.txt` includes the authentication dependencies `PyJWT`, `pwdlib[argon2]` and `email-validator`.

### 3. Configure environment variables

Create a `.env` file in the project root (or copy `.env.example`).

```env
GROQ_API_KEY=your_groq_api_key
JWT_SECRET_KEY=your_generated_secret_key
ACCESS_TOKEN_EXPIRE_MINUTES=60
```

Generate a unique JWT secret using:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Never commit the actual `.env` file or share access tokens.

### 4. Configure OCR

Install Tesseract OCR. The current Windows configuration expects the executable at:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

Adjust the path in the document processing configuration if necessary.

## Running the Application

Open two terminals from the project root and keep both running.

**Terminal 1 — FastAPI backend**

```bash
conda activate ai_document_env
python -m uvicorn src.api.main:app
```

**Terminal 2 — Streamlit frontend**

```bash
conda activate ai_document_env
python -m streamlit run frontend/app.py
```

- Application: http://localhost:8501
- API documentation: http://127.0.0.1:8000/docs
- Backend health check: http://127.0.0.1:8000/health

## API Endpoints

| Method | Endpoint | Authentication | Description |
|---|---|---|---|
| GET | `/` | No | Application information |
| GET | `/health` | No | Backend health check |
| POST | `/auth/register` | No | Register a user |
| POST | `/auth/login` | No | Obtain access token |
| GET | `/auth/me` | Bearer JWT | Retrieve current user profile |
| POST | `/upload` | Bearer JWT | Process and associate PDF with user |
| POST | `/ask` | Bearer JWT | Ask questions or generate summaries for an authorized document |

Protected endpoints require `Authorization: Bearer <access_token>`. The `/ask` endpoint accepts a question, document ID and optional conversation history.

## Example Questions

- What is the main objective of this document?
- Explain the important concepts in simple English.
- What are the key findings and conclusions?
- Generate a short summary of the document.
- Generate a detailed summary of the entire document.
- Explain the second point in more detail.

## Application Screenshots


<!-
### Login and Registration
![Login](screenshots/01_login.png)
![Registration](screenshots/02_registration.png)

### Document Workspace
![Dashboard](screenshots/03_dashboard.png)
![PDF Upload](screenshots/04_pdf_upload.png)

### Question Answering and Summarization
![Question Answering](screenshots/05_question_answering.png)
![Short Summary](screenshots/06_short_summary.png)
![Detailed Summary](screenshots/07_detailed_summary.png)


### FastAPI Documentation
![Swagger](screenshots/8_fastapi_swagger.png)
 -->
## Testing Checklist

- [ ] Registration, duplicate email rejection and login validation
- [ ] Missing, invalid and expired JWT rejection
- [ ] Cross-user document and conversation isolation
- [ ] Normal and scanned PDF processing
- [ ] Question answering, follow-up questions and unavailable-information handling
- [ ] Short and detailed summaries
- [ ] Embedding and summary cache reuse
- [ ] PDF preview, download and conversation export
- [ ] Conversation persistence and logout cleanup
- [ ] API failure, rate-limit and timeout handling

## Real-World Applications

- Enterprise knowledge management and internal documentation
- Research paper exploration
- Technical manuals and product documentation
- Business report analysis
- Educational document assistance

## Limitations

- Currently supports PDF documents; OCR accuracy depends on scan quality.
- LLM responses and summaries may contain omissions or errors.
- Large documents can require multiple API calls and encounter Groq rate limits.
- Relevant document text is transmitted to the external LLM provider; avoid uploading confidential information without appropriate authorization.
- Local storage and shared content-hash caches are intended for a prototype, not strict tenant isolation.
- Deleting a conversation does not automatically revoke document access or erase cached embeddings and summaries.
- Legacy conversations without an assigned owner are not visible to new accounts.
- Production deployment requires HTTPS, login rate limiting, stronger session revocation, data retention controls and security testing.

## Future Enhancements

- Multi-document retrieval and additional file formats
- Hybrid search and reranking
- Automated RAG quality evaluation and latency benchmarks
- Role-based access control and password recovery
- Tenant-isolated storage and document deletion controls
- Docker-based deployment and production monitoring

## Skills Demonstrated

Python, Generative AI, Retrieval-Augmented Generation, NLP, semantic embeddings, vector databases, prompt engineering, document processing, REST APIs, authentication, SQL, Streamlit and Git version control.

## Author

**Kartik Wasu** — AI/ML and Generative AI enthusiast

## Acknowledgements

Built using open-source Python libraries and Groq LLM inference as an AI/ML portfolio project.
