# AI Document Intelligence & Enterprise Knowledge Assistant

## Project Overview
An AI-powered document assistant that allows users to upload documents and ask questions based on their content.

## Problem Statement
Organizations store large amounts of information in PDF documents. Finding relevant information manually is time-consuming. This project aims to simplify document search and question answering using Retrieval-Augmented Generation (RAG).

## Objectives
- Upload and process PDF documents.
- Extract text from normal and scanned PDF pages.
- Use OCR to extract text from images and scanned pages.
- Clean and preprocess extracted text.
- Divide text into smaller chunks.
- Generate embeddings.
- Store document vectors in a vector database.
- Retrieve relevant information using RAG.
- Generate answers using an LLM.
- Display answers with document references.

## Technology Stack
- Python
- LangChain
- Groq API
- ChromaDB
- PyMuPDF
- Tesseract OCR
- Pytesseract
- Pillow
- FastAPI
- Streamlit

## Project Progress

- **Day 1:** Initial project setup and GitHub configuration.
- **Day 2:** Created project folder structure and installed dependencies.
- **Day 3:** Implemented PDF text extraction and text file storage.
- **Day 4:** Implemented text cleaning and preprocessing.
- **Day 5:** Implemented text chunking with configurable chunk size and overlap.
- **Day 6:** Added OCR support for scanned PDF pages using Tesseract.
- **Day 7:** Implemented text embeddings using Sentence Transformers.
- Generated 384-dimensional vectors using all-MiniLM-L6-v2.
- Saved generated embeddings for future vector database integration.
-**Day 8:** Integrated ChromaDB vector database.
- Stored text chunks, embeddings and metadata.
- Implemented persistent vector storage.
- **Day 9:** Implemented semantic search using ChromaDB.
- Converted user queries into embeddings.
- Retrieved top 3 relevant document chunks.
- Implemented similarity-based document retrieval.

- Generated `extracted_text.txt`, `cleaned_text.txt`, and `chunks.json` for the document processing pipeline.
### Day 10 – RAG Question Answering Pipeline

- Integrated Groq LLM with the existing retrieval pipeline.
- Retrieved relevant document chunks using ChromaDB.
- Generated answers using retrieved document context.
- Implemented context-based prompting.
- Added source chunk information to chatbot responses.
- Tested question answering using PDF documents.

### Day 11 – Conversational RAG with Memory

- Implemented conversational RAG functionality.
- Added conversation history management.
- Implemented follow-up question rewriting.
- Integrated ChromaDB semantic retrieval.
- Connected GPT-OSS 120B through Groq.
- Generated context-based conversational answers.
- Added conversation reset functionality.
- Displayed retrieved source chunk IDs.
## Day 12 – FastAPI Backend Setup

**Work Completed:**
- Created FastAPI backend application.
- Configured Uvicorn server to run the backend.
- Created Home API endpoint (`GET /`).
- Created Health Check API endpoint (`GET /health`).
- Explored automatic API documentation using Swagger UI.
- Tested API endpoints and verified successful responses.

**Technologies Used:**
- FastAPI
- Uvicorn
- Python

**Learning Outcomes:**
- Understood REST API fundamentals.
- Learned how to create GET endpoints using FastAPI.
- Learned how to run and test a backend server.
- Understood Swagger UI for API testing.

---

## Day 13 – PDF Upload API Development

**Work Completed:**
- Developed a PDF upload endpoint (`POST /upload`) using FastAPI.
- Implemented PDF file validation.
- Added empty-file validation.
- Added a 20 MB file size restriction.
- Used PyMuPDF to validate uploaded PDF documents.
- Implemented unique filenames to prevent overwriting existing files.
- Saved uploaded PDF documents automatically inside `data/uploads/`.
- Tested PDF upload functionality using Swagger UI.

**Technologies Used:**
- FastAPI
- Python
- PyMuPDF
- Uvicorn
- python-multipart

**Learning Outcomes:**
- Learned how to handle file uploads using FastAPI.
- Understood `UploadFile` and `File`.
- Learned PDF validation and file handling.
- Tested POST API endpoints using Swagger UI.
## Day 14 – RAG Pipeline Integration with FastAPI

**Work Completed:**
- Integrated the existing document processing pipeline with FastAPI.
- Connected PDF extraction, text cleaning, and text chunking modules.
- Integrated Sentence Transformers for embedding generation.
- Connected ChromaDB for vector storage and retrieval.
- Developed the PDF upload and processing API (`POST /upload`).
- Developed the question-answering API (`POST /ask`).
- Integrated the Groq GPT-OSS 120B model through the existing RAG pipeline.
- Tested document upload and question answering using Swagger UI.

**Technologies Used:**
- Python
- FastAPI
- Uvicorn
- LangChain
- Groq GPT-OSS 120B
- Sentence Transformers
- ChromaDB
- PyMuPDF

**Learning Outcomes:**
- Learned how to integrate multiple Python modules with FastAPI.
- Understood the end-to-end Retrieval-Augmented Generation (RAG) workflow.
- Learned how to connect document processing with vector databases.
- Understood how APIs can connect an LLM-based application with a frontend.

**Current Project Progress:**

Integrated the PDF processing and RAG pipeline with the FastAPI backend. The application is designed to accept PDF documents, process their content, store embeddings in ChromaDB, and answer questions using the Groq LLM.

## Day 15 – Professional Streamlit Frontend

**Objective:** Developed a professional and user-friendly frontend for the AI Document Intelligence & Enterprise Knowledge Assistant using Streamlit.

**Work Completed:**
- Created an interactive dashboard using Streamlit.
- Designed a professional sidebar and application layout.
- Implemented PDF upload functionality.
- Connected the frontend with the existing FastAPI backend.
- Integrated the `/upload` endpoint for document processing.
- Integrated the `/ask` endpoint for AI-powered question answering.
- Implemented a chat interface with session-based message history.
- Displayed document processing status and available source information.
- Added backend connection status and error handling.
## Day 16 – Interactive Streamlit Chat Interface

- Developed an interactive document question-answering interface using Streamlit.
- Integrated the frontend with FastAPI upload and question-answering endpoints.
- Implemented backend connectivity checking.
- Added PDF upload and document processing functionality.
- Implemented chat history management using Streamlit session state.
- Added expandable retrieved document sources.
- Implemented loading indicators, request timeouts and error handling.
- Tested communication between the frontend and backend.
## Day 17 – Persistent Conversational AI Chatbot

- Integrated SQLite for permanent conversation and message storage.
- Designed a relational database with conversations and messages tables.
- Implemented a ChatGPT-style conversation history sidebar.
- Added new conversation creation and conversation deletion.
- Implemented automatic conversation title generation.
- Added document-specific conversation management.
- Implemented persistent storage of user questions, AI answers, retrieved sources and timestamps.
- Added saved document restoration for previous conversations.
- Integrated recent conversation context with the RAG pipeline.
- Implemented conversation retrieval after application restart.
## Day 18 – Optimized RAG Pipeline and Chatbot Integration

- Implemented model caching to avoid repeated embedding model initialization.
- Replaced subprocess execution with direct Python function calls.
- Implemented SHA-256-based duplicate PDF detection.
- Added document-specific ChromaDB collections.
- Implemented batch embedding generation.
- Integrated the optimized backend with the Streamlit chatbot.
- Added document processing and answer generation time indicators.
- Implemented cached document restoration.
- Added page-wise source references.
- Preserved permanent SQLite conversation history.
- Added conversation deletion confirmation.
- Implemented cached backend connectivity checks.
### Day 20 – Frontend Enhancement and System Testing

- Enhanced the Streamlit frontend with a professional user interface.
- Implemented PDF preview and download functionality.
- Added conversation export functionality.
- Integrated document processing and response time metrics.
- Improved error handling and backend connectivity.
- Resolved backend import errors.
- Successfully verified FastAPI endpoints and database connectivity.
- Frontend connectivity troubleshooting is currently in progress.

**Status:** Final integration and testing in progress.### Day 20 – Frontend Enhancement and System Testing

- Enhanced the Streamlit frontend with a professional user interface.
- Implemented PDF preview and download functionality.
- Added conversation export functionality.
- Integrated document processing and response time metrics.
- Improved error handling and backend connectivity.
- Resolved backend import errors.
- Successfully verified FastAPI endpoints and database connectivity.
- Frontend connectivity troubleshooting is currently in progress.

**Status:** Final integration and testing in progress.### Day 20 – Frontend Enhancement and System Testing

- Enhanced the Streamlit frontend with a professional user interface.
- Implemented PDF preview and download functionality.
- Added conversation export functionality.
- Integrated document processing and response time metrics.
- Improved error handling and backend connectivity.
- Resolved backend import errors.
- Successfully verified FastAPI endpoints and database connectivity.
- Frontend connectivity troubleshooting is currently in progress.

**Status:** Final integration and testing in progress.

**Technologies Used:** Python, FastAPI, Streamlit, SQLite, ChromaDB, Sentence Transformers, LangChain, Groq, PyMuPDF and Tesseract OCR.


**Technologies Used:**
- Python
- Streamlit
- Requests
- FastAPI
- ChromaDB
- LangChain
- Groq LLM

**Outcome:** Developed a web-based AI document assistant that allows users to upload PDF files and ask questions about their documents through an interactive interface.

