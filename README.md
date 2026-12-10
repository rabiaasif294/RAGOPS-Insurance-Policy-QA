# RAGOps – Insurance Policy Question Answering System

## 1. Project Overview

RAGOps is a Retrieval-Augmented Generation (RAG) system that answers questions using information retrieved from insurance policy documents.

The system processes policy PDFs, extracts and cleans their text, divides the content into chunks, generates embeddings, and stores them in Qdrant. When a user submits a question, the system retrieves relevant policy information and uses Google Gemini to generate a context-grounded answer.

The project focuses on building a scalable, maintainable, observable, and reliable RAG application.

## 2. Key Features

- PDF text extraction and preprocessing.
- Document chunking and embedding generation.
- Vector storage and semantic search using Qdrant.
- Google Gemini integration for answer generation.
- FastAPI backend for serving questions.
- Source-grounded responses.
- RAG evaluation using Ragas.
- Monitoring and observability with Prometheus.
- Load testing with Locust.
- Reliability and error-handling tests.
- Docker-based deployment.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| LLM provider | Google Gemini API |
| Embedding model | Sentence Transformers – `all-MiniLM-L6-v2` |
| Vector database | Qdrant |
| Backend API | FastAPI |
| API server | Uvicorn |
| RAG evaluation | Ragas |
| Load testing | Locust |
| Monitoring | Prometheus |
| Containerization | Docker and Docker Compose |
| Testing | Pytest |

## 4. System Architecture

The application follows this general workflow:

1. **Document ingestion:** Extract text from insurance policy PDFs.
2. **Preprocessing:** Clean and divide extracted text into manageable chunks.
3. **Embedding generation:** Convert document chunks into vector embeddings.
4. **Vector storage:** Store embeddings and associated document information in Qdrant.
5. **Question processing:** Receive user questions through the FastAPI application.
6. **Retrieval:** Search Qdrant for relevant policy content.
7. **Answer generation:** Use Google Gemini to generate an answer based on retrieved context.
8. **Evaluation and monitoring:** Evaluate response quality, monitor application behavior, and test performance and reliability.

## 5. Project Structure

```text
RAGOPS-Insurance-Policy-QA/
│
├── config/
├── data/
├── docs/
├── evaluation/
├── monitoring/
├── results/
├── src/
│   ├── api.py
│   ├── clean_chunk.py
│   ├── extract_pdfs.py
│   ├── generate_embeddings.py
│   ├── ingest_qdrant.py
│   ├── search_qdrant.py
│   ├── rag_pipeline.py
│   ├── evaluate_rag.py
│   ├── analyze_load_tests.py
│   └── observability.py
│
├── tests/
│   ├── load/
│   │   ├── locustfile.py
│   │   └── README.md
│   └── test_reliability.py
│
├── .env.example
├── .gitignore
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── requirements-loadtest.txt
└── README.md
```

## 6. Configuration

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install the required dependencies.
4. Copy `.env.example` to `.env`.
5. Add your own Google Gemini API key and required configuration values to `.env`.
6. Configure the Qdrant connection using the project configuration.

**Security:** Never commit `.env`, API keys, credentials, private datasets, or other sensitive information.

## 7. Installation

Clone the repository:

```bash
git clone https://github.com/<YOUR-GITHUB-USERNAME>/RAGOPS-Insurance-Policy-QA.git
cd RAGOPS-Insurance-Policy-QA
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```cmd
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure the `.env` file using `.env.example` as a reference.

## 8. Running with Docker Compose

Ensure Docker Desktop is running.

Start the application and supporting services:

```bash
docker compose -f compose.yaml up -d
```

Check service status:

```bash
docker compose -f compose.yaml ps
```

View logs:

```bash
docker compose -f compose.yaml logs
```

Stop the services:

```bash
docker compose -f compose.yaml down
```

## 9. Application Endpoints

| Service | URL |
|---|---|
| FastAPI application | http://localhost:8000 |
| API health check | http://localhost:8000/health |
| Interactive API documentation | http://localhost:8000/docs |
| Qdrant dashboard | http://localhost:6333/dashboard |
| Prometheus dashboard | http://localhost:9090 |

The health endpoint reports application status, Qdrant connectivity, collection information, and configured model details.

## 10. Evaluation and Testing

The project includes evaluation and testing components for assessing RAG quality, application reliability, and scalability.

### RAG Evaluation

The evaluation pipeline uses Ragas to assess retrieval and answer quality.

### Load Testing

Locust is used to simulate concurrent requests and evaluate application performance under load.

Install load-testing dependencies:

```bash
pip install -r requirements-loadtest.txt
```

Load-test implementation: `tests/load/locustfile.py`.

### Reliability Testing

Pytest tests cover request validation, retryable errors, fallback model behavior, and permanent error handling.

Run tests:

```bash
pytest -v
```

## 11. Monitoring and Observability

Prometheus is included in the Docker Compose deployment for monitoring.

The application also includes observability functionality for tracking application behavior and supporting performance analysis.

Prometheus dashboard:

http://localhost:9090

## 12. Dataset

The project uses UBL insurance policy documents as its source material, subject to the instructor-approved dataset snapshot.

Policy documents and other private or restricted data should remain outside the public Git repository unless explicitly approved for sharing.

## 13. Security and Data Management

- Store API credentials in `.env`.
- Keep `.env` excluded from Git.
- Use `.env.example` to document required configuration variables without exposing secrets.
- Keep private datasets and generated model or vector artifacts out of public commits unless required and approved.
- Review staged files before every commit.

## 14. Development Status

The project includes the following implemented components:

- Document processing and ingestion pipeline.
- Embedding generation and Qdrant integration.
- Gemini-powered RAG question-answering pipeline.
- FastAPI application and health monitoring.
- RAG evaluation.
- Monitoring and observability.
- Locust-based load testing.
- Reliability and error-handling tests.
- Docker Compose deployment.

## 15. Future Improvements

- Add authentication and authorization.
- Introduce additional LLM providers.
- Improve retrieval strategies and reranking.
- Add a dedicated user interface.
- Expand automated testing and continuous integration.
- Improve production deployment and scaling capabilities.
