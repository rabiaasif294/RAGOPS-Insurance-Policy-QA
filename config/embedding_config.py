from sentence_transformers import SentenceTransformer

from config.settings import get_settings


def load_embedding_model():
    """Load and return the configured sentence embedding model."""

    settings = get_settings()

    model = SentenceTransformer(settings.embedding_model)

    return model