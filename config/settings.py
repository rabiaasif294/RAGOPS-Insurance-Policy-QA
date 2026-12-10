
import os
from dataclasses import dataclass

from dotenv import load_dotenv


# Load environment variables from the project's .env file.
load_dotenv()


@dataclass
class Settings:
    gemini_api_key: str
    gemini_model: str
    gemini_fallback_model: str | None
    app_env: str
    debug: bool
    qdrant_host: str
    qdrant_port: int
    qdrant_collection: str
    embedding_model: str


def get_settings() -> Settings:
    """Load and return application settings."""

    api_key = os.getenv(
        "GEMINI_API_KEY", ""
    ).strip()

    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is missing. "
            "Check your local .env file."
        )

    gemini_model = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.8-flash"
    ).strip()

    if not gemini_model:
        raise ValueError(
            "GEMINI_MODEL cannot be empty."
        )

    fallback_model = os.getenv(
        "GEMINI_FALLBACK_MODEL",
        "gemini-3.5-flash-lite"
    ).strip()

    # An empty fallback disables automatic failover.
    if not fallback_model:
        fallback_model = None

    # Prevent calling the same model twice.
    if fallback_model == gemini_model:
        fallback_model = None

    return Settings(
        gemini_api_key=api_key,
        gemini_model=gemini_model,
        gemini_fallback_model=fallback_model,

        app_env=os.getenv(
            "APP_ENV", "development"
        ),

        debug=os.getenv(
            "DEBUG", "False"
        ).lower() in ("true", "1", "yes"),

        qdrant_host=os.getenv(
            "QDRANT_HOST", "localhost"
        ),

        qdrant_port=int(
            os.getenv("QDRANT_PORT", "6333")
        ),

        qdrant_collection=os.getenv(
            "QDRANT_COLLECTION", "insurance_policies"
        ),

        embedding_model=os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2"
        ),
    )
