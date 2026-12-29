::: {align="center"}
# DocuMind AI

### Intelligent Document Research Assistant

**Upload documents. Ask questions in natural language. Get grounded
answers with source references.**

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React-61DAFB?logo=react&logoColor=20232A)](https://react.dev/)
[![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![RAG](https://img.shields.io/badge/AI-RAG%20%7C%20Semantic%20Search-7C3AED)](#how-it-works)
[![Tests](https://img.shields.io/badge/Tests-196%20passed-brightgreen)](#testing)
:::

------------------------------------------------------------------------

## Overview

DocuMind AI is a full-stack document research application built around a
Retrieval-Augmented Generation (RAG) pipeline. Authenticated users can
upload PDF, DOCX, and TXT files, ask questions about their content, and
receive AI-generated answers grounded in retrieved document passages.

The application is designed to make document-based question answering
more useful and trustworthy: answers include source references, and the
system can return an **insufficient-context** response rather than
inventing an answer when the indexed documents do not contain the
requested information.

> **Project status:** Functional local application. Cloud hosting is not
> currently configured; the repository is available for code review and
> local setup.

## Key features

-   **Multi-format ingestion:** PDF, DOCX, and TXT uploads, with a 10 MB
    per-file limit.
-   **Document processing:** Text extraction, overlapping chunking, and
    metadata handling.
-   **Semantic retrieval:** Sentence Transformer embeddings and vector
    similarity search.
-   **Hybrid search:** Combines semantic relevance with keyword matching
    for specific names, figures, and terms.
-   **Grounded question answering:** Uses retrieved passages as context
    for the local language model.
-   **Source references:** Displays source excerpts and page information
    where available.
-   **Insufficient-context handling:** Avoids presenting unsupported
    answers when documents lack the requested information.
-   **Authentication and isolation:** JWT authentication, Argon2
    password hashing, and per-user document/vector filtering.
-   **Background indexing:** Processes uploads asynchronously using
    Celery and a Redis-compatible broker.
-   **Document management:** Lists uploaded documents, monitors indexing
    status, and supports deletion.
-   **React interface:** Dashboard, upload feedback, document selection,
    and research workspace.

## How it works

``` mermaid
flowchart TD
    U[User] --> FE[React frontend]
    FE --> API[FastAPI REST API]
    API --> AUTH[JWT authentication]
    API --> DB[(PostgreSQL)]
    API --> Q[Background task queue]
    Q --> CW[Celery worker]
    CW --> EX[PDF / DOCX / TXT extraction]
    EX --> CH[Text chunking]
    CH --> EMB[Sentence Transformer embeddings]
    EMB --> VS[(ChromaDB vector store)]
    API --> RET[Hybrid retrieval]
    VS --> RET
    RET --> GEN[Answer generation with Ollama]
    GEN --> API
    API --> FE
```

### Question-answering flow

1.  A user uploads a document through the React interface.
2.  FastAPI validates the file and stores its metadata and ownership in
    PostgreSQL.
3.  A background task extracts text, creates overlapping chunks,
    generates embeddings, and indexes them in ChromaDB.
4.  The user selects an indexed document and submits a question.
5.  Hybrid retrieval finds relevant chunks while applying user and
    document filters.
6.  Ollama generates an answer using the retrieved context.
7.  The frontend displays the answer and source references, or an
    insufficient-context result.

## Technology stack

  Area                      Technologies
  ------------------------- -------------------------------------------
  Backend                   Python, FastAPI, Pydantic
  Frontend                  React 19, Vite, React Router
  API communication         Axios
  Relational database       PostgreSQL, SQLAlchemy, Alembic
  Vector database           ChromaDB (HTTP server)
  Embeddings                Sentence Transformers, `all-MiniLM-L6-v2`
  LLM                       Ollama, `qwen3:1.7b`
  Retrieval                 Hybrid semantic and keyword search
  Background processing     Celery, Memurai (Redis-compatible broker)
  Authentication            JWT, Argon2 password hashing
  Testing                   pytest
  Development environment   Windows, PowerShell

## Security and data isolation

-   Passwords are hashed with Argon2; plaintext passwords are not
    stored.
-   Protected API endpoints use bearer access tokens.
-   Public registration cannot assign administrative privileges.
-   Document listing, detail, question-answering, and deletion enforce
    ownership.
-   Vector retrieval filters by owner and, where applicable, selected
    document.
-   Uploads are restricted to supported file types and a 10 MB size
    limit.
-   File validation includes format/signature checks.
-   Environment files, local databases, uploaded files, and generated
    artifacts are excluded from version control.

## API overview

Interactive API documentation is available at `/docs` when the backend
is running.

  --------------------------------------------------------------------------------
  Method                  Endpoint                         Purpose
  ----------------------- -------------------------------- -----------------------
  `GET`                   `/`                              API welcome message

  `GET`                   `/health`                        Health check

  `POST`                  `/auth/register`                 Register a user

  `POST`                  `/auth/login`                    Obtain an access token

  `GET`                   `/auth/me`                       Get the authenticated
                                                           user

  `GET`                   `/documents`                     List the current user's
                                                           documents

  `POST`                  `/documents/upload`              Upload a document

  `GET`                   `/documents/{document_id}`       Get document metadata

  `POST`                  `/documents/{document_id}/ask`   Ask a question about a
                                                           document

  `DELETE`                `/documents/{document_id}`       Delete an owned
                                                           document
  --------------------------------------------------------------------------------

Protected document endpoints require a bearer token. The login endpoint
accepts OAuth2 form fields (`username` containing the email address, and
`password`).

## Local setup

The project is developed and tested on Windows. These steps describe
local development; cloud hosting is not required.

### Prerequisites

Install and configure:

-   Python 3.14
-   Node.js and npm
-   PostgreSQL
-   [Ollama](https://ollama.com/) with the `qwen3:1.7b` model
-   [Memurai Developer Edition](https://www.memurai.com/) or another
    compatible Redis broker
-   ChromaDB (installed through the Python requirements)

The local development configuration uses PostgreSQL on port `5432`,
ChromaDB on `8001`, Ollama on `11434`, and the Redis-compatible broker
on `6380`.

### 1. Clone the repository

``` powershell
git clone https://github.com/prateek6542/documind-ai.git
cd documind-ai
```

### 2. Create and activate a virtual environment

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install backend dependencies

``` powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

``` powershell
Copy-Item .env.example .env
```

Open `.env` and configure your local PostgreSQL credentials and a strong
JWT secret. Keep `.env` private; never commit it or share its contents.
The committed `.env.example` contains placeholders only.

The application supports `DATABASE_URL` for a hosted PostgreSQL
connection. If it is not set, the application uses `DB_HOST`, `DB_PORT`,
`DB_NAME`, `DB_USER`, and `DB_PASSWORD` for the local database.

### 5. Prepare PostgreSQL

Create the database and role specified in `.env`, then apply the schema
migrations:

``` powershell
alembic upgrade head
```

### 6. Start the local language model

Start Ollama and download the model:

``` powershell
ollama pull qwen3:1.7b
```

Ensure Ollama is available at `http://localhost:11434`.

### 7. Start ChromaDB

In a separate PowerShell window, from the repository root:

``` powershell
.\.venv\Scripts\Activate.ps1
chroma run --path ".\chroma_data" --host 127.0.0.1 --port 8001
```

Keep this process running while using the application.

### 8. Start the backend

In another PowerShell window:

``` powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --reload
```

-   Backend: `http://127.0.0.1:8000`
-   API documentation: `http://127.0.0.1:8000/docs`

### 9. Start the frontend

In another PowerShell window:

``` powershell
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite (typically `http://localhost:5173`).
The Vite development proxy forwards `/api` requests to FastAPI.

### Background indexing

Document indexing is handled by Celery. Keep the configured
Redis-compatible broker (Memurai in the local Windows setup) and the
Celery worker running while testing uploads. Start the worker using the
Celery application entry point configured in the project.

## Testing

The backend test suite had **196 passing tests** at the latest verified
project checkpoint.

``` powershell
pytest -v
```

Coverage includes document processing, upload validation, chunking,
embeddings, vector storage, retrieval, answer generation, API behavior,
authentication, ownership isolation, and multi-document retrieval
scenarios.

Frontend checks:

``` powershell
cd frontend
npm run lint
npm run build
```

The frontend lint and production build both passed at the latest
verified checkpoint.

## Repository structure

``` text
documind-ai/
├── app/
│   ├── routers/          # Authentication and document API routes
│   ├── services/         # Processing, retrieval, embeddings, vector store, LLM
│   ├── tasks/            # Background document indexing tasks
│   ├── models/           # Database models
│   └── main.py           # FastAPI application entry point
├── frontend/
│   └── src/
│       ├── api/          # API client
│       ├── context/      # Authentication state
│       └── pages/        # Login, dashboard, research workspace
├── migrations/           # Alembic database migrations
├── tests/                # Backend automated tests
├── .env.example          # Safe environment-variable template
├── alembic.ini
├── requirements.txt
└── README.md
```

## Current limitations

-   No public hosted demo is available at present.
-   The local RAG pipeline uses Ollama, so the model must be running
    locally.
-   PDF extraction is text-based; scanned PDFs requiring OCR are not
    currently supported.
-   DOCX extraction does not provide reliable original page numbers.
-   Source references identify retrieved passages; they do not guarantee
    that every generated statement is fully entailed by its cited
    passage.
-   Background processing depends on the configured broker and worker
    being available.

## Roadmap

-   [x] FastAPI backend and React frontend
-   [x] PDF, DOCX, and TXT ingestion
-   [x] RAG pipeline with local embeddings and LLM
-   [x] PostgreSQL persistence and Alembic migrations
-   [x] JWT authentication and per-user document isolation
-   [x] Asynchronous document indexing
-   [x] Hybrid retrieval and retrieval-quality benchmark
-   [x] Source filtering and insufficient-context handling
-   [x] Backend tests and frontend lint/build checks
-   [ ] Public deployment and hosted demo
-   [ ] Managed cloud vector storage and object storage
-   [ ] OCR support for scanned documents

## Why this project

DocuMind AI brings together practical backend engineering and applied
AI: API design, authentication, relational data modelling, asynchronous
processing, document parsing, embedding generation, vector search,
retrieval evaluation, and a React application. The emphasis is on a
working end-to-end system with access control and testable
behavior---not just a prompt connected to an LLM.

------------------------------------------------------------------------

::: {align="center"}
**Built as a hands-on project in backend engineering and applied AI.**
:::
