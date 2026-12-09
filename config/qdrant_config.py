from qdrant_client import QdrantClient

from config.settings import get_settings


def create_qdrant_client():
    """Create and return a Qdrant client."""

    settings = get_settings()

    client = QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
    )

    return client