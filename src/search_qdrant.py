
import argparse
import sys
from pathlib import Path

import numpy as np

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.embedding_config import load_embedding_model
from config.qdrant_config import create_qdrant_client
from config.settings import get_settings


# --------------------------------------------------
# SEARCH CONFIGURATION
# --------------------------------------------------

EXPECTED_DIMENSIONS = 384
DEFAULT_LIMIT = 5


# --------------------------------------------------
# SEARCH QDRANT
# --------------------------------------------------

def search_policy_chunks(
    client,
    model,
    collection_name,
    question,
    limit=DEFAULT_LIMIT,
):
    """Embed a question and retrieve matching policy chunks."""

    if not question or not question.strip():
        raise ValueError("Search question cannot be empty.")

    if limit < 1 or limit > 50:
        raise ValueError("Search limit must be between 1 and 50.")

    # Convert the question into a normalized embedding.
    query_vector = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]

    query_vector = np.asarray(
        query_vector,
        dtype=np.float32
    )

    if query_vector.shape != (EXPECTED_DIMENSIONS,):
        raise ValueError(
            f"Expected a {EXPECTED_DIMENSIONS}-dimensional query "
            f"vector, got {query_vector.shape}."
        )

    if not np.isfinite(query_vector).all():
        raise ValueError("Query vector contains invalid values.")

    # Search the Qdrant collection.
    response = client.query_points(
        collection_name=collection_name,
        query=query_vector.tolist(),
        limit=limit,
        with_payload=True,
    )

    return response.points


# --------------------------------------------------
# DISPLAY SEARCH RESULTS
# --------------------------------------------------

def display_results(question, results):

    print("\n" + "=" * 65)
    print("SEMANTIC SEARCH RESULTS")
    print("=" * 65)

    print("\nQuestion:")
    print(question)

    if not results:
        print("\nNo matching policy sections were found.")
        return

    print(f"\nResults found: {len(results)}")

    for rank, result in enumerate(results, start=1):

        payload = result.payload or {}

        print("\n" + "-" * 65)

        print(f"Rank: {rank}")

        print(f"Similarity score: {result.score:.4f}")

        print(
            "Document:",
            payload.get("document_name", "Unknown")
        )

        print(
            "Document ID:",
            payload.get("document_id", "Unknown")
        )

        print(
            "Page:",
            payload.get("page_number", "Unknown")
        )

        print(
            "Chunk ID:",
            payload.get("chunk_id", "Unknown")
        )

        print(
            "Parent chunk:",
            payload.get("parent_chunk_id", "Unknown")
        )

        print(
            "Extraction source:",
            payload.get("source_type", "Unknown")
        )

        print("\nPolicy text:")

        print(
            payload.get(
                "text",
                "No text available."
            )
        )

    print("\n" + "=" * 65)


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Search UBL insurance policies using Qdrant."
    )

    parser.add_argument(
        "--query",
        type=str,
        help="Natural-language question about an insurance policy."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="Number of matching chunks to retrieve."
    )

    args = parser.parse_args()

    question = args.query

    if not question:
        question = input(
            "\nEnter your insurance-policy question: "
        )

    settings = get_settings()

    collection_name = settings.qdrant_collection

    print("\nLoading embedding model...")

    model = load_embedding_model()

    print("Embedding model loaded.")

    print("\nConnecting to Qdrant...")

    client = create_qdrant_client()

    try:

        existing_collections = {
            collection.name
            for collection in client.get_collections().collections
        }

        if collection_name not in existing_collections:
            raise RuntimeError(
                f"Qdrant collection '{collection_name}' "
                "does not exist. Run the ingestion script first."
            )

        collection_info = client.get_collection(
            collection_name
        )

        vector_config = (
            collection_info.config.params.vectors
        )

        if vector_config.size != EXPECTED_DIMENSIONS:
            raise ValueError(
                "Qdrant collection has an unexpected vector dimension."
            )

        print("Qdrant connection successful.")

        print("Collection:", collection_name)

        print("\nSearching for relevant policy sections...")

        results = search_policy_chunks(
            client=client,
            model=model,
            collection_name=collection_name,
            question=question,
            limit=args.limit,
        )

        display_results(
            question,
            results
        )

    finally:
        client.close()


# --------------------------------------------------
# SCRIPT ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
