from google import genai

from config.settings import get_settings


def create_gemini_client():
    """Create and return a Google Gemini API client."""

    settings = get_settings()

    client = genai.Client(
        api_key=settings.gemini_api_key
    )

    return client