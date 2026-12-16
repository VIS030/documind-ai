# DocuMind AI
### Enterprise Document Intelligence Engine | RAG | LLM | FastAPI

**DocuMind AI** is an AI-powered document intelligence system that enables users to interact with their documents using natural language. It leverages **Retrieval-Augmented Generation (RAG)**, semantic search, vector embeddings, and locally hosted Large Language Models (LLMs) to retrieve relevant information and generate context-aware answers.

The system allows users to upload PDF and DOCX documents, process their content, retrieve relevant document chunks, and ask questions with source references and page-level citations.

---

## Overview

Traditional document search relies heavily on manually locating information using keywords. DocuMind AI addresses this limitation by combining semantic retrieval with Large Language Models.

Instead of searching for exact words, the system understands the semantic meaning of a query, retrieves relevant document content, and uses that context to generate an answer.

### Key Capabilities

- **Document Ingestion:** Upload and process PDF and DOCX files.
- **Text Extraction:** Extract textual content from uploaded documents.
- **Intelligent Chunking:** Split documents into smaller, overlapping text segments.
- **Semantic Search:** Generate vector embeddings and retrieve relevant content.
- **Vector Similarity Search:** Use FAISS for efficient similarity-based retrieval.
- **Context-Aware Generation:** Generate answers using retrieved document context.
- **Source Attribution:** Return source filenames and page references.
- **Local LLM Integration:** Generate responses using Ollama without relying on paid cloud LLM APIs.
- **REST API:** Access document processing and question-answering functionality through FastAPI and Swagger UI.

---

## System Architecture

```text
             USER
               |
               v
       FastAPI REST API
               |
               v
       Document Upload
               |
               v
        Text Extraction
          (PDF / DOCX)
               |
               v
       Text Chunking
       (600 / 120)
               |
               v
     Sentence Transformers
       (all-MiniLM-L6-v2)
               |
               v
        Vector Embeddings
               |
               v
        FAISS Vector Store
               |
               v
         USER QUESTION
               |
               v
       Semantic Retrieval
               |
               v
       Relevant Context
               |
               v
        Ollama + Qwen2.5
               |
               v
       Contextual Answer
               |
               v
      Answer + Source Pages
```

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| API Server | Uvicorn |
| AI Architecture | Retrieval-Augmented Generation (RAG) |
| Language Model | Qwen2.5 1.5B |
| LLM Runtime | Ollama |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| NLP | Sentence Transformers |
| Document Processing | PyMuPDF, python-docx |
| Data Validation | Pydantic |
| API Documentation | Swagger UI |

---

## RAG Pipeline

DocuMind AI follows a multi-stage Retrieval-Augmented Generation pipeline.

### 1. Document Ingestion
Users upload supported PDF or DOCX documents through the REST API.

### 2. Text Extraction
The system extracts textual information and retains document metadata, including page references where available.

### 3. Text Chunking
Extracted text is divided into smaller chunks to improve retrieval accuracy.

Initial configuration:
- Chunk Size: 600
- Chunk Overlap: 120

### 4. Embedding Generation
The Sentence Transformers model `all-MiniLM-L6-v2` converts text chunks into numerical vector representations.

### 5. Vector Storage
FAISS stores the generated embeddings and enables similarity-based retrieval.

### 6. Semantic Retrieval
When a user submits a question, the system searches the vector store and retrieves the most relevant document chunks.

### 7. LLM Response Generation
The retrieved context is passed to the locally running Qwen2.5 model through Ollama to generate a context-aware response.

### 8. Source Attribution
The API returns the generated answer along with relevant document references and page numbers.

---

## Project Structure

```text
DocuMind-AI/
│
├── app/
│   ├── api/
│   ├── core/
│   ├── models/
│   ├── schemas/
│   ├── services/
│   └── main.py
│
├── evaluation/
│
├── load_tests/
│
├── storage/
│
├── tests/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

*Note: The exact internal folder structure may differ depending on the implementation.*

---

## Installation and Setup

### Prerequisites

- Python 3.11+
- Ollama
- Git
- Windows, Linux, or macOS

### 1. Clone the Repository

```bash
git clone https://github.com/VIS030/documind-ai.git
cd documind-ai
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install and Start Ollama

Install Ollama from:

https://ollama.com/

Download the required model:

```bash
ollama pull qwen2.5:1.5b
```

Start the Ollama server in a separate terminal:

```bash
ollama serve
```

### 5. Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a reference.

Example configuration:

```env
APP_NAME=DocuMind AI
APP_VERSION=1.0.0
DEBUG=false

HOST=127.0.0.1
PORT=8000

STORAGE_DIR=storage
MAX_UPLOAD_BYTES=10485760
ALLOWED_EXTENSIONS=.pdf,.docx

CHUNK_SIZE=600
CHUNK_OVERLAP=120

EMBEDDING_MODEL=all-MiniLM-L6-v2
EMBEDDING_BATCH_SIZE=16

TOP_K=4
SIMILARITY_THRESHOLD=0.25

OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:1.5b
OLLAMA_TIMEOUT=120

LLM_TEMPERATURE=0.1
LLM_MAX_TOKENS=512
```

### 6. Start the Backend

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

---

## API Documentation

DocuMind AI provides interactive API documentation through FastAPI Swagger UI.

**Swagger UI:**

http://127.0.0.1:8000/docs

**Health Check:**

http://127.0.0.1:8000/health

### Main API Operations

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API root |
| GET | `/health` | Health check |
| POST | `/api/v1/documents/upload` | Upload documents |
| GET | `/api/v1/documents` | List documents |
| GET | `/api/v1/documents/{id}` | Retrieve document details |
| DELETE | `/api/v1/documents/{id}` | Delete a document |
| POST | `/api/v1/ask` | Ask questions |
| GET | `/api/v1/stats` | Retrieve system statistics |

*Refer to the running Swagger UI for the exact request schemas and available operations.*

---

## Example: Ask a Question

Send a POST request to:

```text
/api/v1/ask
```

Example request:

```json
{
  "question": "What is the main purpose of this report?",
  "document_ids": [
    "YOUR_DOCUMENT_ID"
  ],
  "top_k": 4
}
```

Example response structure:

```json
{
  "success": true,
  "question": "What is the main purpose of this report?",
  "answer": "The report provides information about global health indicators and Sustainable Development Goals.",
  "sources": [
    {
      "document_id": "YOUR_DOCUMENT_ID",
      "filename": "report.pdf",
      "page_number": 18,
      "score": 0.425
    }
  ],
  "llm_used": true
}
```

*The response above illustrates the expected response structure; actual answers and retrieval scores depend on the uploaded document and query.*

---

## Configuration and Optimization

The system uses configurable parameters to control document processing, retrieval, and LLM generation.

| Parameter | Default | Description |
|---|---:|---|
| Chunk Size | 600 | Maximum chunk size |
| Chunk Overlap | 120 | Overlapping text between chunks |
| Embedding Model | all-MiniLM-L6-v2 | Text embedding model |
| Top K | 4 | Number of chunks retrieved |
| Similarity Threshold | 0.25 | Retrieval similarity threshold |
| LLM Model | qwen2.5:1.5b | Local language model |
| Temperature | 0.1 | Response generation temperature |
| Max Tokens | 512 | Maximum generated response tokens |

---

## Current Project Status

- [x] FastAPI backend running
- [x] PDF document upload
- [x] Document text extraction
- [x] Embedding generation
- [x] FAISS-based semantic retrieval
- [x] Ollama local LLM integration
- [x] Context-aware question answering
- [x] Source filename and page references
- [ ] Comprehensive retrieval evaluation
- [ ] Load and scalability benchmarking
- [ ] Production deployment

*Status should be updated as additional features and tests are verified.*

---

## Future Enhancements

- Multi-document question answering
- Improved retrieval through hybrid search
- Re-ranking for better retrieval relevance
- Conversation memory and multi-turn interactions
- Advanced evaluation using Recall@K and MRR
- Performance benchmarking and load testing
- Authentication and role-based access control
- Cloud deployment and monitoring

---

## Design Principles

DocuMind AI is designed around the following principles:

- **Local-first AI:** Run language models locally using Ollama.
- **Context-grounded responses:** Generate answers using retrieved document information.
- **Traceability:** Provide source references to help users verify answers.
- **Modularity:** Keep document processing, retrieval, and generation as separate components.
- **Configurable architecture:** Allow key parameters to be adjusted through environment variables.

---

## Author

**Vishav**

AI & Data Science | Python | Generative AI | RAG | Backend Development

GitHub: https://github.com/VIS030

---

## License

This project is available under the MIT License. Add a `LICENSE` file to the repository if you intend to distribute it under that license.
