
from google import genai
from google.genai import types

from config.settings import get_settings


# --------------------------------------------------
# GEMINI HTTP CONFIGURATION
# --------------------------------------------------

# HttpOptions timeout is specified in milliseconds.
GEMINI_TIMEOUT_MS = 45_000

# One attempt means the original request only.
# Disable internal SDK retries so our RAG pipeline
# controls primary-to-fallback model switching.
GEMINI_MAX_ATTEMPTS = 1


# --------------------------------------------------
# CREATE GEMINI CLIENT
# --------------------------------------------------

def create_gemini_client():
    """
    Create and return a configured Google Gemini API client.

    Request behavior:
    - 45-second HTTP timeout.
    - No automatic SDK-level retries.
    - Application-level fallback is handled by rag_pipeline.py.
    """

    settings = get_settings()

    http_options = types.HttpOptions(
        timeout=GEMINI_TIMEOUT_MS,

        retry_options=types.HttpRetryOptions(
            attempts=GEMINI_MAX_ATTEMPTS
        ),
    )

    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=http_options,
    )

    return client
