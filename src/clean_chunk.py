
import csv
import json
import math
import re
import unicodedata

from collections import defaultdict
from pathlib import Path


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INPUT_FILE = PROCESSED_DIR / "extracted_pages.jsonl"

CLEANED_OUTPUT = PROCESSED_DIR / "cleaned_pages.jsonl"

CHUNKS_OUTPUT = PROCESSED_DIR / "chunks.jsonl"

REPORT_OUTPUT = PROCESSED_DIR / "chunking_report.csv"


# --------------------------------------------------
# CHUNKING CONFIGURATION
# --------------------------------------------------

CHUNK_SIZE = 1600

CHUNK_OVERLAP = 240


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

def clean_text(text):
    """
    Normalize extracted PDF text.

    Preserves paragraph boundaries and important
    policy wording while removing formatting noise.
    """

    if not text:
        return ""

    # Normalize Unicode representation.
    text = unicodedata.normalize("NFKC", text)

    # Replace invalid Unicode characters.
    text = text.encode(
        "utf-8", errors="replace"
    ).decode("utf-8")

    # Remove null characters.
    text = text.replace("\x00", "")

    # Normalize line endings.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Normalize special whitespace.
    text = re.sub(
        r"[\u00a0\u2007\u202f]",
        " ",
        text
    )

    lines = text.split("\n")

    paragraphs = []
    current_lines = []

    index = 0

    while index < len(lines):

        line = re.sub(
            r"[ \t]+",
            " ",
            lines[index]
        ).strip()

        # Blank line indicates a paragraph boundary.
        if not line:

            if current_lines:
                paragraphs.append(
                    " ".join(current_lines)
                )

                current_lines = []

            index += 1
            continue

        # Join words split by PDF line wrapping.
        if (
            line.endswith("-")
            and index + 1 < len(lines)
        ):

            next_line = re.sub(
                r"[ \t]+",
                " ",
                lines[index + 1]
            ).strip()

            if next_line:
                line = line[:-1] + next_line
                index += 1

        current_lines.append(line)

        index += 1

    # Add the final paragraph.
    if current_lines:
        paragraphs.append(
            " ".join(current_lines)
        )

    return "\n\n".join(paragraphs).strip()


# --------------------------------------------------
# SPLIT LONG SENTENCES
# --------------------------------------------------

def split_long_unit(unit):
    """
    Split a sentence or paragraph that exceeds
    the configured chunk size.
    """

    if len(unit) <= CHUNK_SIZE:
        return [unit]

    words = unit.split()

    pieces = []
    current = ""

    for word in words:

        # Handle an unusually long individual word.
        if len(word) > CHUNK_SIZE:

            if current:
                pieces.append(current)
                current = ""

            for start in range(
                0, len(word), CHUNK_SIZE
            ):
                pieces.append(
                    word[start:start + CHUNK_SIZE]
                )

            continue

        candidate = (
            f"{current} {word}".strip()
        )

        if len(candidate) <= CHUNK_SIZE:

            current = candidate

        else:

            if current:
                pieces.append(current)

            current = word

    if current:
        pieces.append(current)

    return pieces


# --------------------------------------------------
# CREATE SENTENCE UNITS
# --------------------------------------------------

def create_text_units(text):
    """
    Split cleaned text into sentence-level units.

    These units help avoid breaking sentences
    unnecessarily during chunk creation.
    """

    paragraphs = re.split(
        r"\n\s*\n",
        text
    )

    units = []

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        sentences = re.split(
            r"(?<=[.!?])\s+",
            paragraph
        )

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            units.extend(
                split_long_unit(sentence)
            )

    return units


# --------------------------------------------------
# OVERLAP GENERATION
# --------------------------------------------------

def get_overlap_text(previous_chunk):
    """
    Take the end of the previous chunk to provide
    contextual overlap with the next chunk.
    """

    if len(previous_chunk) <= CHUNK_OVERLAP:
        return previous_chunk

    overlap = previous_chunk[-CHUNK_OVERLAP:]

    # Avoid starting in the middle of a word.
    first_space = overlap.find(" ")

    if first_space != -1:
        overlap = overlap[first_space + 1:]

    return overlap.strip()


# --------------------------------------------------
# CREATE CHUNKS
# --------------------------------------------------

def create_chunks(text):
    """
    Combine sentence units into chunks while
    respecting chunk size and overlap settings.
    """

    units = create_text_units(text)

    chunks = []
    current_units = []

    for unit in units:

        if not current_units:
            current_units.append(unit)
            continue

        candidate = " ".join(
            current_units + [unit]
        )

        if len(candidate) <= CHUNK_SIZE:

            current_units.append(unit)

        else:

            previous_chunk = " ".join(
                current_units
            )

            chunks.append(previous_chunk)

            # Prepare context from the previous chunk.
            overlap = get_overlap_text(
                previous_chunk
            )

            # Make sure overlap + next unit
            # does not exceed the chunk limit.
            while (
                overlap
                and len(overlap) + 1 + len(unit) > CHUNK_SIZE
            ):

                if " " in overlap:
                    overlap = overlap.split(" ", 1)[1]
                else:
                    overlap = ""

            current_units = (
                [overlap] if overlap else []
            )

            current_units.append(unit)

    # Save the last chunk.
    if current_units:

        chunks.append(
            " ".join(current_units)
        )

    return [
        chunk.strip()
        for chunk in chunks
        if chunk.strip()
    ]


# --------------------------------------------------
# READ AND CLEAN EXTRACTED PAGES
# --------------------------------------------------

def load_and_clean_pages():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    records = []

    with INPUT_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            if not line.strip():
                continue

            record = json.loads(line)

            required_fields = [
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

            cleaned = clean_text(
                record["text"]
            )

            cleaned_record = {
                **record,
                "text": cleaned,
                "character_count": len(cleaned),
            }

            records.append(cleaned_record)

    records.sort(
        key=lambda item: (
            item["document_id"],
            int(item["page_number"])
        )
    )

    return records


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main():

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Starting document cleaning and chunking...")

    pages = load_and_clean_pages()

    print(f"Loaded pages: {len(pages)}")

    # ----------------------------------------------
    # Save cleaned page records
    # ----------------------------------------------

    with CLEANED_OUTPUT.open(
        "w",
        encoding="utf-8"
    ) as file:

        for page in pages:

            file.write(
                json.dumps(
                    page,
                    ensure_ascii=False
                ) + "\n"
            )

    # ----------------------------------------------
    # Group pages by document
    # ----------------------------------------------

    documents = defaultdict(list)

    for page in pages:

        documents[
            page["document_id"]
        ].append(page)

    report_rows = []

    total_chunks = 0

    # ----------------------------------------------
    # Process each document
    # ----------------------------------------------

    with CHUNKS_OUTPUT.open(
        "w",
        encoding="utf-8"
    ) as output_file:

        for document_id, document_pages in documents.items():

            print(
                f"\nProcessing: "
                f"{document_pages[0]['document_name']}"
            )

            document_chunks = []
            chunk_index = 0

            native_pages = 0
            ocr_pages = 0
            empty_pages = 0

            for page in document_pages:

                text = page["text"]

                source_type = page.get(
                    "source_type",
                    "unknown"
                )

                if source_type == "native_text":
                    native_pages += 1

                elif source_type == "ocr":
                    ocr_pages += 1

                if not text.strip():

                    empty_pages += 1
                    continue

                page_chunks = create_chunks(text)

                for chunk_text in page_chunks:

                    chunk_index += 1

                    chunk_id = (
                        f"{document_id}-"
                        f"chunk-{chunk_index:04d}"
                    )

                    chunk_record = {
                        "chunk_id": chunk_id,
                        "document_id": document_id,
                        "document_name": page["document_name"],
                        "filename": page["filename"],
                        "page_number": page["page_number"],
                        "page_start": page["page_number"],
                        "page_end": page["page_number"],
                        "chunk_index": chunk_index,
                        "text": chunk_text,
                        "character_count": len(chunk_text),
                        "estimated_tokens": math.ceil(
                            len(chunk_text) / 4
                        ),
                        "source_type": source_type,
                    }

                    output_file.write(
                        json.dumps(
                            chunk_record,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    document_chunks.append(
                        chunk_record
                    )

            # --------------------------------------
            # Document-level report
            # --------------------------------------

            lengths = [
                chunk["character_count"]
                for chunk in document_chunks
            ]

            chunks_created = len(document_chunks)

            if chunks_created > 0 and empty_pages == 0:
                status = "SUCCESS"

            elif chunks_created > 0:
                status = "PARTIAL"

            else:
                status = "FAILED"

            report_rows.append({

                "document_id": document_id,

                "document_name":
                    document_pages[0]["document_name"],

                "total_pages":
                    len(document_pages),

                "native_text_pages":
                    native_pages,

                "ocr_pages":
                    ocr_pages,

                "empty_pages":
                    empty_pages,

                "chunks_created":
                    chunks_created,

                "min_chunk_characters":
                    min(lengths) if lengths else 0,

                "max_chunk_characters":
                    max(lengths) if lengths else 0,

                "average_chunk_characters":
                    round(
                        sum(lengths) / len(lengths),
                        2
                    ) if lengths else 0,

                "status":
                    status,
            })

            total_chunks += chunks_created

            print(
                f"Pages: {len(document_pages)} | "
                f"Chunks: {chunks_created} | "
                f"Status: {status}"
            )

    # ----------------------------------------------
    # Save chunking report
    # ----------------------------------------------

    report_fields = [
        "document_id",
        "document_name",
        "total_pages",
        "native_text_pages",
        "ocr_pages",
        "empty_pages",
        "chunks_created",
        "min_chunk_characters",
        "max_chunk_characters",
        "average_chunk_characters",
        "status",
    ]

    with REPORT_OUTPUT.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=report_fields
        )

        writer.writeheader()
        writer.writerows(report_rows)

    # ----------------------------------------------
    # Final summary
    # ----------------------------------------------

    print("\n----------------------------------")
    print("DOCUMENT CHUNKING COMPLETED")
    print("----------------------------------")

    print(f"Pages processed: {len(pages)}")

    print(f"Documents processed: {len(documents)}")

    print(f"Total chunks created: {total_chunks}")

    print(f"Chunk size: {CHUNK_SIZE}")

    print(f"Chunk overlap: {CHUNK_OVERLAP}")

    print(f"\nCleaned pages: {CLEANED_OUTPUT}")

    print(f"Chunks: {CHUNKS_OUTPUT}")

    print(f"Report: {REPORT_OUTPUT}")


if __name__ == "__main__":
    main()
