
import logging
import sys
import time

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from prometheus_client import make_asgi_app


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ==================================================
# 2. PROJECT IMPORTS
# ==================================================

from config.embedding_config import load_embedding_model
from config.gemini_config import create_gemini_client
from config.qdrant_config import create_qdrant_client
from config.settings import get_settings

from rag_pipeline import (
    retrieve_policy_chunks,
    build_context,
    generate_answer,
)

from observability import (
    configure_logging,
    RequestObservabilityMiddleware,
    QDRANT_UP,
    RAG_QUERIES,
    RAG_QUERY_DURATION,
    QDRANT_RETRIEVAL_DURATION,
    GEMINI_GENERATION_DURATION,
    GEMINI_REQUESTS,
)


# ==================================================
# 3. LOGGING CONFIGURATION
# ==================================================

configure_logging()

logger = logging.getLogger("ragops.api")


# ==================================================
# 4. APPLICATION CONFIGURATION
# ==================================================

EXPECTED_DIMENSIONS = 384

DEFAULT_TOP_K = 5

MAX_TOP_K = 10

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "The available policy documents do not contain "
    "sufficient relevant information to answer this question."
)


# ==================================================
# 5. REQUEST MODEL
# ==================================================

class QuestionRequest(BaseModel):
    """Validate incoming insurance questions."""

    question: str = Field(
        min_length=3,
        max_length=1000,
        description="Question about an insurance policy.",
        examples=[
            "Does the Home Insurance policy cover fire damage?"
        ],
    )

    top_k: int = Field(
        default=DEFAULT_TOP_K,
        ge=1,
        le=MAX_TOP_K,
        description="Number of policy passages to retrieve.",
    )


# ==================================================
# 6. RESPONSE MODELS
# ==================================================

class SourceReference(BaseModel):
    """Information about a retrieved policy source."""

    source_label: str
    document_name: str
    document_id: str
    page_number: int | str
    chunk_id: str
    similarity_score: float


class QuestionResponse(BaseModel):
    """Structured RAG API response."""

    question: str
    answer: str
    status: str
    retrieved_count: int
    model: str
    sources: list[SourceReference]


class HealthResponse(BaseModel):
    """Application health information."""

    status: str
    qdrant_status: str
    collection_name: str
    points_count: int
    embedding_model: str
    gemini_model: str


# ==================================================
# 7. APPLICATION LIFESPAN
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize shared resources when the API starts.

    Load the embedding model and initialize clients once.
    Reuse them for incoming requests.
    """

    qdrant_client = None
    gemini_client = None

    QDRANT_UP.set(0)

    logger.info("Starting RAGOps API...")

    try:

        settings = get_settings()

        # ------------------------------------------
        # Load embedding model
        # ------------------------------------------

        logger.info("Loading embedding model...")

        embedding_model = load_embedding_model()

        if (
            embedding_model.get_embedding_dimension()
            != EXPECTED_DIMENSIONS
        ):
            raise RuntimeError(
                "Embedding model dimension mismatch."
            )

        logger.info("Embedding model loaded successfully.")

        # ------------------------------------------
        # Connect to Qdrant with retries
        # ------------------------------------------

        logger.info("Connecting to Qdrant...")

        collection_info = None

        for attempt in range(1, 16):

            try:

                qdrant_client = create_qdrant_client()

                collection_info = qdrant_client.get_collection(
                    settings.qdrant_collection
                )

                break

            except Exception as error:

                if qdrant_client is not None:
                    qdrant_client.close()
                    qdrant_client = None

                if attempt == 15:
                    raise RuntimeError(
                        "Qdrant did not become available "
                        "after 15 attempts."
                    ) from error

                logger.warning(
                    "Qdrant not ready. Attempt %s/15. "
                    "Retrying in 2 seconds. Error: %s",
                    attempt,
                    type(error).__name__,
                )

                time.sleep(2)

        if qdrant_client is None or collection_info is None:
            raise RuntimeError(
                "Unable to connect to Qdrant."
            )

        if collection_info.status.value != "green":
            raise RuntimeError(
                "Qdrant collection is not healthy."
            )

        vector_config = (
            collection_info.config.params.vectors
        )

        if vector_config.size != EXPECTED_DIMENSIONS:
            raise RuntimeError(
                "Qdrant collection has an incorrect vector dimension."
            )

        point_count = qdrant_client.count(
            collection_name=settings.qdrant_collection,
            exact=True,
        ).count

        if point_count == 0:
            raise RuntimeError(
                "Qdrant collection contains no vectors."
            )

        logger.info(
            "Qdrant connected. Points available: %s",
            point_count,
        )

        QDRANT_UP.set(1)

        # ------------------------------------------
        # Initialize Gemini client
        # ------------------------------------------

        logger.info("Initializing Gemini client...")

        gemini_client = create_gemini_client()

        logger.info("Gemini client initialized.")

        logger.info(
            "Primary Gemini model: %s",
            settings.gemini_model,
        )

        logger.info(
            "Fallback Gemini model: %s",
            settings.gemini_fallback_model or "Disabled",
        )

        # ------------------------------------------
        # Store shared resources
        # ------------------------------------------

        app.state.settings = settings
        app.state.embedding_model = embedding_model
        app.state.qdrant_client = qdrant_client
        app.state.gemini_client = gemini_client
        app.state.points_count = point_count

        logger.info("RAGOps API startup completed.")

        yield

    except Exception:

        logger.exception(
            "RAGOps API startup failed."
        )

        raise

    finally:

        QDRANT_UP.set(0)

        if qdrant_client is not None:
            qdrant_client.close()

        if gemini_client is not None:

            close_method = getattr(
                gemini_client,
                "close",
                None,
            )

            if callable(close_method):

                try:
                    close_method()

                except Exception:
                    logger.exception(
                        "Error while closing Gemini client."
                    )

        logger.info(
            "RAGOps API resources released."
        )


# ==================================================
# 8. CREATE FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="RAGOps Insurance Policy QA API",

    description=(
        "Insurance policy question-answering API "
        "using Sentence Transformers, Qdrant and Google Gemini."
    ),

    version="1.0.0",

    lifespan=lifespan,
)


# ==================================================
# 8.1. MONITORING AND OBSERVABILITY
# ==================================================

app.add_middleware(RequestObservabilityMiddleware)

app.mount("/metrics", make_asgi_app())


# ==================================================
# 9. ROOT ENDPOINT
# ==================================================

@app.get("/")
def root():
    """Return API information."""

    return {
        "message": "RAGOps Insurance Policy QA API",
        "version": "1.0.0",
        "status": "running",
        "documentation": "/docs",
        "health": "/health",
    }


# ==================================================
# 10. HEALTH ENDPOINT
# ==================================================

@app.get(
    "/health",
    response_model=HealthResponse,
)
def health_check(request: Request):
    """Check the API and Qdrant collection health."""

    settings = request.app.state.settings

    qdrant_client = request.app.state.qdrant_client

    try:

        collection_info = qdrant_client.get_collection(
            settings.qdrant_collection
        )

        point_count = qdrant_client.count(
            collection_name=settings.qdrant_collection,
            exact=True,
        ).count

        if collection_info.status.value != "green":
            raise RuntimeError(
                "Qdrant collection is not healthy."
            )

        QDRANT_UP.set(1)

        return HealthResponse(
            status="healthy",
            qdrant_status=collection_info.status.value,
            collection_name=settings.qdrant_collection,
            points_count=point_count,
            embedding_model=settings.embedding_model,
            gemini_model=settings.gemini_model,
        )

    except Exception as error:

        QDRANT_UP.set(0)

        logger.exception(
            "Health check failed."
        )

        raise HTTPException(
            status_code=503,
            detail="A required service is unavailable.",
        ) from error


# ==================================================
# 11. QUESTION ANSWERING ENDPOINT
# ==================================================

@app.post(
    "/api/v1/query",
    response_model=QuestionResponse,
)
def query_policy(
    body: QuestionRequest,
    request: Request,
):
    """
    Accept an insurance question and return a grounded answer.

    Supports automatic Gemini model failover and tracks
    RAG, Qdrant and Gemini performance metrics.
    """

    question = body.question.strip()

    if len(question) < 3:
        raise HTTPException(
            status_code=422,
            detail="Question must contain at least 3 characters.",
        )

    settings = request.app.state.settings

    embedding_model = request.app.state.embedding_model

    qdrant_client = request.app.state.qdrant_client

    gemini_client = request.app.state.gemini_client

    collection_name = settings.qdrant_collection

    query_start = time.perf_counter()

    outcome = "error"

    try:

        logger.info(
            "Received an insurance-policy question."
        )

        # ------------------------------------------
        # Retrieve relevant policy passages
        # ------------------------------------------

        retrieval_start = time.perf_counter()

        try:

            retrieved_chunks = retrieve_policy_chunks(
                question=question,
                embedding_model=embedding_model,
                qdrant_client=qdrant_client,
                collection_name=collection_name,
                top_k=body.top_k,
            )

        finally:

            QDRANT_RETRIEVAL_DURATION.observe(
                time.perf_counter() - retrieval_start
            )

        logger.info(
            "Retrieved %s relevant passages.",
            len(retrieved_chunks),
        )

        # ------------------------------------------
        # Handle insufficient retrieval evidence
        # ------------------------------------------

        if not retrieved_chunks:

            outcome = "insufficient_evidence"

            return QuestionResponse(
                question=question,
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                status="insufficient_evidence",
                retrieved_count=0,
                model=settings.gemini_model,
                sources=[],
            )

        # ------------------------------------------
        # Build source-labelled context
        # ------------------------------------------

        context, sources = build_context(
            retrieved_chunks
        )

        # ------------------------------------------
        # Generate answer through Gemini
        # ------------------------------------------

        generation_start = time.perf_counter()

        try:

            answer, model_used = generate_answer(
                question=question,
                context=context,
                gemini_client=gemini_client,
                model_name=settings.gemini_model,
                fallback_model_name=settings.gemini_fallback_model,
                return_model=True,
            )

        except Exception:

            GEMINI_REQUESTS.labels(
                outcome="error"
            ).inc()

            raise

        else:

            GEMINI_REQUESTS.labels(
                outcome="success"
            ).inc()

        finally:

            GEMINI_GENERATION_DURATION.observe(
                time.perf_counter() - generation_start
            )

        logger.info(
            "RAG answer generated successfully using model: %s",
            model_used,
        )

        outcome = "answered"

        # ------------------------------------------
        # Return structured response
        # ------------------------------------------

        return QuestionResponse(
            question=question,
            answer=answer,
            status="answered",
            retrieved_count=len(retrieved_chunks),
            model=model_used,
            sources=sources,
        )

    except Exception as error:

        logger.exception(
            "Question processing failed."
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "The question could not be processed. "
                "Check application logs."
            ),
        ) from error

    finally:

        RAG_QUERIES.labels(
            outcome=outcome
        ).inc()

        RAG_QUERY_DURATION.observe(
            time.perf_counter() - query_start
        )


# ==================================================
# 12. SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "src.api:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
