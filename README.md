
# DocuMind AI

An AI-powered document research assistant built with Python.

## Project Status

Phase 01 — Foundation and Project Setup

## Current Features

- FastAPI application
- Home endpoint
- Health-check endpoint
- Interactive API documentation
- Python virtual environment
- Git version control

## Technology Stack

- Python 3.14
- FastAPI
- Uvicorn
- Pydantic Settings

## Run Locally

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Start the server:

```powershell
python -m uvicorn app.main:app --reload
```

Open the API documentation:

http://127.0.0.1:8000/docs

## Planned Features

- Document upload and text extraction
- Retrieval-Augmented Generation (RAG)
- Semantic search
- AI answers with source citations
- PostgreSQL and vector search
- Automated testing and deployment
