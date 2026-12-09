
import json
import sys
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np

# --------------------------------------------------
# PROJECT PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npz"

CHUNKS_FILE = PROCESSED_DIR / "embedding_chunks.jsonl"

REPORT_FILE = PROCESSED_DIR / "embedding_report.json"

# --------------------------------------------------
# QDRANT CONFIGURATION
# --------------------------------------------------

from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)

from config.qdrant_config import create_qdrant_client
from config.settings import get_settings


BATCH_SIZE = 64


# --------------------------------------------------
# LOAD JSONL METADATA
# --------------------------------------------------

def load_embedding_chunks():
    """Load model-ready text chunks and metadata."""

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Embedding chunks file not found: {CHUNKS_FILE}"
        )

    records = []

    with CHUNKS_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            record = json.loads(line)

            required_fields = [
                "chunk_id",
                "parent_chunk_id",
                "document_id",
                "document_name",
                "filename",
                "page_number",
                "text",
            ]

            for field in required_fields:
                if field not in record:
                    raise ValueError(
                        f"Missing field '{field}' "
                        f"on line {line_number}"
                    )

            if not record["text"].strip():
                raise ValueError(
                    f"Empty text found on line {line_number}"
                )

            records.append(record)

    if not records:
        raise ValueError(
            "No embedding chunks were found."
        )

    return records


# --------------------------------------------------
# LOAD AND VALIDATE EMBEDDING VECTORS
# --------------------------------------------------

def load_embeddings():
    """Load saved NumPy vectors and their corresponding IDs."""

    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(
            f"Embedding file not found: {EMBEDDINGS_FILE}"
        )

    with np.load(
        EMBEDDINGS_FILE,
        allow_pickle=False
    ) as data:

        vectors = data["embeddings"].copy()

        chunk_ids = data["chunk_ids"].astype(str).tolist()

    if vectors.ndim != 2:
        raise ValueError(
            "Embedding matrix must be two-dimensional."
        )

    if len(vectors) != len(chunk_ids):
        raise ValueError(
            "Embedding count and chunk ID count do not match."
        )

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            "Duplicate embedding IDs detected."
        )

    if not np.isfinite(vectors).all():
        raise ValueError(
            "Embedding matrix contains invalid numerical values."
        )

    return vectors, chunk_ids


# --------------------------------------------------
# VERIFY METADATA AND VECTOR ALIGNMENT
# --------------------------------------------------

def validate_data(records, vectors, vector_ids):
    """Ensure every vector matches its correct metadata record."""

    record_ids = [
        record["chunk_id"]
        for record in records
    ]

    if record_ids != vector_ids:
        raise ValueError(
            "Embedding IDs and metadata IDs do not match "
            "in the same order."
        )

    dimensions = vectors.shape[1]

    if dimensions != 384:
        raise ValueError(
            f"Expected 384-dimensional vectors, got {dimensions}."
        )

    if len(records) != len(vectors):
        raise ValueError(
            "Number of metadata records and vectors differs."
        )

    if not np.allclose(
        np.linalg.norm(vectors, axis=1),
        1.0,
        atol=1e-4
    ):
        raise ValueError(
            "Some embedding vectors are not normalized."
        )

    # Verify against the embedding generation report.
    with REPORT_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    if report["embedding_dimensions"] != dimensions:
        raise ValueError(
            "Embedding dimensions do not match the report."
        )

    if report["embedding_chunks"] != len(records):
        raise ValueError(
            "Embedding count does not match the report."
        )

    return dimensions


# --------------------------------------------------
# CREATE OR VERIFY QDRANT COLLECTION
# --------------------------------------------------

def ensure_collection(client, collection_name, dimensions):
    """Create the collection if missing; otherwise validate it."""

    existing_collections = {
        collection.name
        for collection in client.get_collections().collections
    }

    if collection_name not in existing_collections:

        print(f"Creating collection: {collection_name}")

        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=dimensions,
                distance=Distance.COSINE
            )
        )

        print("Collection created successfully.")

    else:

        print(
            f"Collection already exists: {collection_name}"
        )

        collection_info = client.get_collection(
            collection_name
        )

        vector_config = (
            collection_info.config.params.vectors
        )

        existing_size = getattr(
            vector_config,
            "size",
            None
        )

        existing_distance = getattr(
            vector_config,
            "distance",
            None
        )

        distance_name = getattr(
            existing_distance,
            "value",
            str(existing_distance)
        )

        if existing_size != dimensions:

            raise ValueError(
                f"Collection dimension mismatch. "
                f"Expected {dimensions}, got {existing_size}."
            )

        if distance_name.lower() != "cosine":

            raise ValueError(
                "Existing collection does not use cosine distance."
            )

        print("Existing collection configuration verified.")


# --------------------------------------------------
# GENERATE DETERMINISTIC POINT IDS
# --------------------------------------------------

def generate_point_id(collection_name, chunk_id):
    """
    Generate a stable UUID for each embedding chunk.

    Running ingestion again will update existing points
    instead of creating duplicates.
    """

    unique_name = (
        f"ragops-insurance:{collection_name}:{chunk_id}"
    )

    return str(
        uuid5(NAMESPACE_URL, unique_name)
    )


# --------------------------------------------------
# UPLOAD EMBEDDINGS TO QDRANT
# --------------------------------------------------

def upload_embeddings(
    client,
    collection_name,
    records,
    vectors
):
    """Upload vectors and their policy metadata in batches."""

    total_records = len(records)

    for start in range(
        0,
        total_records,
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            total_records
        )

        points = []

        for index in range(start, end):

            record = records[index]

            point_id = generate_point_id(
                collection_name,
                record["chunk_id"]
            )

            # Store all model-ready chunk metadata,
            # including its actual policy text.
            payload = dict(record)

            point = PointStruct(
                id=point_id,
                vector=vectors[index].tolist(),
                payload=payload
            )

            points.append(point)

        response = client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True
        )

        print(
            f"Uploaded points {start + 1}-{end} "
            f"of {total_records}"
        )

        if response.status.name != "COMPLETED":
            raise RuntimeError(
                f"Qdrant upload was not completed: {response}"
            )


# --------------------------------------------------
# VERIFY UPLOADED POINTS
# --------------------------------------------------

def verify_upload(client, collection_name, expected_count):
    """Verify that all expected points exist in Qdrant."""

    collection_info = client.get_collection(
        collection_name
    )

    count_result = client.count(
        collection_name=collection_name,
        exact=True
    )

    actual_count = count_result.count

    print("\nQDRANT COLLECTION INFORMATION")

    print("Collection:", collection_name)

    print("Collection status:", collection_info.status)

    print("Expected points:", expected_count)

    print("Actual points:", actual_count)

    print(
        "Vector dimensions:",
        collection_info.config.params.vectors.size
    )

    if actual_count != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} points but found "
            f"{actual_count}."
        )

    print("\nAll uploaded points verified successfully.")


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main():

    print("Starting Qdrant ingestion pipeline...")

    settings = get_settings()

    collection_name = settings.qdrant_collection

    # Load local files.
    print("\nLoading embedding vectors...")

    vectors, vector_ids = load_embeddings()

    print("Loading embedding metadata...")

    records = load_embedding_chunks()

    # Validate all data before modifying Qdrant.
    dimensions = validate_data(
        records,
        vectors,
        vector_ids
    )

    print("\nDATA VALIDATION")

    print("Embedding records:", len(records))

    print("Vector dimensions:", dimensions)

    print("Vector and metadata alignment: Verified")

    # Connect to Qdrant.
    print("\nConnecting to Qdrant...")

    client = create_qdrant_client()

    try:

        ensure_collection(
            client,
            collection_name,
            dimensions
        )

        # Upload points.
        print("\nUploading embeddings...")

        upload_embeddings(
            client,
            collection_name,
            records,
            vectors
        )

        # Verify point count.
        verify_upload(
            client,
            collection_name,
            len(records)
        )

    finally:
        client.close()

    print("\n===================================")

    print("QDRANT INGESTION COMPLETED")

    print("===================================")


if __name__ == "__main__":
    main()
