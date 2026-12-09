import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


# Add the project root to Python's module search path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Import project configuration modules.
from config.embedding_config import load_embedding_model
from config.settings import get_settings

# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "chunks.jsonl"

MODEL_CHUNKS_FILE = PROCESSED_DIR / "embedding_chunks.jsonl"

EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npz"

REPORT_FILE = PROCESSED_DIR / "embedding_report.json"


# ==================================================
# 2. EMBEDDING CONFIGURATION
# ==================================================

MAX_CONTENT_TOKENS = 220

TOKEN_OVERLAP = 30

BATCH_SIZE = 16


# ==================================================
# 3. LOAD SOURCE CHUNKS
# ==================================================

def load_source_chunks():
    """Read and validate the existing text chunks."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    records = []

    with INPUT_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            record = json.loads(line)

            required_fields = [
                "chunk_id",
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
                        f"on JSONL line {line_number}"
                    )

            if not isinstance(record["text"], str):
                raise ValueError(
                    f"Invalid text on JSONL line {line_number}"
                )

            if not record["text"].strip():
                continue

            records.append(record)

    if not records:
        raise ValueError(
            "No valid source chunks were found."
        )

    chunk_ids = [
        record["chunk_id"]
        for record in records
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            "Duplicate source chunk IDs were detected."
        )

    return records


# ==================================================
# 4. CHECK TOKEN BOUNDARIES
# ==================================================

def is_word_boundary(token_index, offsets, text):
    """
    Check whether a token position is at a whitespace
    boundary rather than in the middle of a word.
    """

    if token_index <= 0:
        return True

    if token_index >= len(offsets):
        return True

    previous_end = offsets[token_index - 1][1]

    current_start = offsets[token_index][0]

    if current_start <= previous_end:
        return False

    gap = text[previous_end:current_start]

    return any(character.isspace() for character in gap)


# ==================================================
# 5. SPLIT TEXT USING MODEL TOKEN LIMIT
# ==================================================

def split_text_by_tokens(text, tokenizer, model_limit):
    """
    Split text into smaller segments using the
    embedding model's own tokenizer.

    Each segment is checked against the model's
    maximum sequence length, including special tokens.
    """

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
    )

    token_ids = encoded["input_ids"]

    offsets = encoded["offset_mapping"]

    total_tokens = len(token_ids)

    if total_tokens == 0:
        return []

    special_tokens = tokenizer.num_special_tokens_to_add(
        pair=False
    )

    content_limit = min(
        MAX_CONTENT_TOKENS,
        model_limit - special_tokens
    )

    if content_limit <= TOKEN_OVERLAP:
        raise ValueError(
            "Token overlap must be smaller than "
            "the content token limit."
        )

    segments = []

    start = 0

    while start < total_tokens:

        target_end = min(
            start + content_limit,
            total_tokens
        )

        end = target_end

        # Prefer splitting at a word boundary.
        if target_end < total_tokens:

            minimum_end = max(
                start + 1,
                target_end - 30
            )

            for candidate in range(
                target_end,
                minimum_end - 1,
                -1
            ):

                if is_word_boundary(
                    candidate,
                    offsets,
                    text
                ):
                    end = candidate
                    break

        # Check the actual token count of the segment.
        segment = ""
        input_token_count = 0

        while end > start:

            start_char = offsets[start][0]

            end_char = offsets[end - 1][1]

            segment = text[start_char:end_char].strip()

            if segment:

                segment_encoding = tokenizer(
                    segment,
                    add_special_tokens=True,
                    truncation=False,
                )

                input_token_count = len(
                    segment_encoding["input_ids"]
                )

                if input_token_count <= model_limit:
                    break

            end -= 1

        if end <= start or not segment:
            raise ValueError(
                "Unable to create a valid token-safe segment."
            )

        # Count content tokens separately from special tokens.
        content_token_count = len(
            tokenizer(
                segment,
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]
        )

        segments.append({
            "text": segment,
            "content_token_count": content_token_count,
            "input_token_count": input_token_count,
        })

        # Stop after processing the final tokens.
        if end >= total_tokens:
            break

        # Move backwards to preserve token overlap.
        next_start = max(
            start + 1,
            end - TOKEN_OVERLAP
        )

        # Prefer a word boundary for the next segment.
        boundary_limit = min(
            end - 1,
            next_start + 20
        )

        for candidate in range(
            next_start,
            boundary_limit + 1
        ):

            if is_word_boundary(
                candidate,
                offsets,
                text
            ):
                next_start = candidate
                break

        if next_start <= start:
            next_start = end

        start = next_start

    return segments


# ==================================================
# 6. PREPARE MODEL-READY CHUNKS
# ==================================================

def prepare_embedding_chunks(
    source_chunks,
    tokenizer,
    model_limit
):
    """Create token-safe chunks while retaining metadata."""

    embedding_chunks = []

    document_counters = defaultdict(int)

    split_source_count = 0

    token_counts = []

    for source in source_chunks:

        segments = split_text_by_tokens(
            source["text"],
            tokenizer,
            model_limit
        )

        if len(segments) > 1:
            split_source_count += 1

        for part_index, segment in enumerate(
            segments,
            start=1
        ):

            document_id = source["document_id"]

            document_counters[document_id] += 1

            new_index = document_counters[document_id]

            embedding_chunk_id = (
                f"{document_id}-emb-{new_index:05d}"
            )

            record = {
                "chunk_id": embedding_chunk_id,

                "parent_chunk_id": source["chunk_id"],

                "document_id": document_id,

                "document_name": source["document_name"],

                "filename": source["filename"],

                "page_number": source["page_number"],

                "page_start": source.get(
                    "page_start",
                    source["page_number"]
                ),

                "page_end": source.get(
                    "page_end",
                    source["page_number"]
                ),

                "chunk_index": new_index,

                "parent_part_index": part_index,

                "text": segment["text"],

                "character_count": len(segment["text"]),

                "content_token_count": (
                    segment["content_token_count"]
                ),

                "input_token_count": (
                    segment["input_token_count"]
                ),

                "source_type": source.get(
                    "source_type",
                    "unknown"
                ),
            }

            embedding_chunks.append(record)

            token_counts.append(
                segment["input_token_count"]
            )

    return (
        embedding_chunks,
        split_source_count,
        token_counts
    )


# ==================================================
# 7. SAVE JSONL FILE
# ==================================================

def save_jsonl(records, output_path):
    """Write records to a JSONL file."""

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


# ==================================================
# 8. MAIN EMBEDDING PIPELINE
# ==================================================

def main():

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load configuration.
    print("Loading project configuration...")

    settings = get_settings()

    # Load embedding model.
    print("Loading embedding model...")

    model = load_embedding_model()

    tokenizer = model.tokenizer

    model_limit = model.max_seq_length

    dimensions = model.get_embedding_dimension()

    print("\nMODEL INFORMATION")

    print("Model:", settings.embedding_model)

    print("Maximum sequence length:", model_limit)

    print("Embedding dimensions:", dimensions)

    # Ensure offsets are available.
    if not getattr(tokenizer, "is_fast", False):

        raise RuntimeError(
            "A fast tokenizer is required for "
            "token-aware text splitting."
        )

    # ----------------------------------------------
    # Load original chunks
    # ----------------------------------------------

    print("\nLoading source chunks...")

    source_chunks = load_source_chunks()

    print(
        "Original source chunks:",
        len(source_chunks)
    )

    # ----------------------------------------------
    # Prepare token-safe chunks
    # ----------------------------------------------

    print("\nPreparing model-ready chunks...")

    (
        embedding_chunks,
        split_source_count,
        token_counts
    ) = prepare_embedding_chunks(
        source_chunks,
        tokenizer,
        model_limit
    )

    if not embedding_chunks:

        raise ValueError(
            "No model-ready chunks were generated."
        )

    if max(token_counts) > model_limit:

        raise ValueError(
            "A generated chunk exceeds the model token limit."
        )

    print(
        "Model-ready chunks:",
        len(embedding_chunks)
    )

    print(
        "Original chunks that required splitting:",
        split_source_count
    )

    print(
        "Maximum input tokens:",
        max(token_counts)
    )

    # ----------------------------------------------
    # Generate embeddings
    # ----------------------------------------------

    print("\nGenerating embeddings...")

    texts = [
        record["text"]
        for record in embedding_chunks
    ]

    vectors = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    vectors = np.asarray(
        vectors,
        dtype=np.float32
    )

    # ----------------------------------------------
    # Validate embedding vectors
    # ----------------------------------------------

    expected_shape = (
        len(embedding_chunks),
        dimensions
    )

    if vectors.shape != expected_shape:

        raise ValueError(
            f"Unexpected embedding shape: {vectors.shape}. "
            f"Expected: {expected_shape}"
        )

    if not np.isfinite(vectors).all():

        raise ValueError(
            "Embedding vectors contain NaN or infinite values."
        )

    vector_norms = np.linalg.norm(
        vectors,
        axis=1
    )

    if not np.allclose(
        vector_norms,
        1.0,
        atol=1e-4
    ):

        raise ValueError(
            "Some embedding vectors are not normalized."
        )

    # ----------------------------------------------
    # Prepare vector IDs
    # ----------------------------------------------

    chunk_ids = np.array(
        [
            record["chunk_id"]
            for record in embedding_chunks
        ],
        dtype=str
    )

    if len(chunk_ids) != len(set(chunk_ids.tolist())):

        raise ValueError(
            "Duplicate embedding chunk IDs detected."
        )

    # ----------------------------------------------
    # Save model-ready chunks and vectors
    # ----------------------------------------------

    print("\nSaving model-ready chunks...")

    save_jsonl(
        embedding_chunks,
        MODEL_CHUNKS_FILE
    )

    print("Saving embedding vectors...")

    np.savez_compressed(
        EMBEDDINGS_FILE,
        embeddings=vectors,
        chunk_ids=chunk_ids
    )

    # ----------------------------------------------
    # Create embedding report
    # ----------------------------------------------

    report = {
        "model_name": settings.embedding_model,

        "model_max_sequence_length": model_limit,

        "embedding_dimensions": dimensions,

        "source_chunks": len(source_chunks),

        "source_chunks_split": split_source_count,

        "embedding_chunks": len(embedding_chunks),

        "max_content_tokens": MAX_CONTENT_TOKENS,

        "token_overlap": TOKEN_OVERLAP,

        "batch_size": BATCH_SIZE,

        "minimum_input_tokens": min(token_counts),

        "maximum_input_tokens": max(token_counts),

        "average_input_tokens": round(
            sum(token_counts) / len(token_counts),
            2
        ),

        "normalized_embeddings": True,

        "vector_dtype": str(vectors.dtype),

        "all_vectors_finite": bool(
            np.isfinite(vectors).all()
        ),

        "minimum_vector_norm": float(
            vector_norms.min()
        ),

        "maximum_vector_norm": float(
            vector_norms.max()
        ),

        "status": "SUCCESS"
    }

    with REPORT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # ----------------------------------------------
    # Final summary
    # ----------------------------------------------

    print("\n===================================")

    print("EMBEDDING GENERATION COMPLETED")

    print("===================================")

    print(
        "Original chunks:",
        len(source_chunks)
    )

    print(
        "Model-ready chunks:",
        len(embedding_chunks)
    )

    print(
        "Embedding matrix shape:",
        vectors.shape
    )

    print(
        "Embedding dimensions:",
        dimensions
    )

    print(
        "Maximum input tokens:",
        max(token_counts)
    )

    print("All vectors finite: True")

    print("All vectors normalized: True")

    print("\nOUTPUT FILES")

    print("Model-ready chunks:", MODEL_CHUNKS_FILE)

    print("Embedding vectors:", EMBEDDINGS_FILE)

    print("Embedding report:", REPORT_FILE)


# ==================================================
# 9. SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()