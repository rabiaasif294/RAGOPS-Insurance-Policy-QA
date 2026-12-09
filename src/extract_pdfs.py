
import csv
import json
from pathlib import Path

import pymupdf


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

INVENTORY_FILE = PROJECT_ROOT / "docs" / "dataset_inventory.csv"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

JSONL_OUTPUT = PROCESSED_DIR / "extracted_pages.jsonl"
REPORT_OUTPUT = PROCESSED_DIR / "extraction_report.csv"

# Tesseract installation on this Windows machine
TESSDATA_DIR = r"C:\Program Files\Tesseract-OCR\tessdata"

# Pages with fewer characters than this will be checked using OCR.
MIN_NATIVE_CHARACTERS = 50


def clean_text(text):
    """Remove invalid Unicode characters and normalize whitespace."""

    text = text.encode("utf-8", errors="replace").decode("utf-8")
    return text.strip()


def extract_page_text(page):
    """
    Extract text normally first.
    Use OCR only when normal extraction produces very little text.
    """

    native_text = clean_text(page.get_text("text"))

    if len(native_text) >= MIN_NATIVE_CHARACTERS:
        return native_text, "native_text", ""

    try:
        text_page = page.get_textpage_ocr(
            language="eng",
            dpi=300,
            full=True,
            tessdata=TESSDATA_DIR,
        )

        ocr_text = clean_text(
            page.get_text("text", textpage=text_page)
        )

        if len(ocr_text) > len(native_text):
            return ocr_text, "ocr", ""

        return native_text, "native_text", ""

    except Exception as error:
        return native_text, "native_text", str(error)


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if not INVENTORY_FILE.exists():
        raise FileNotFoundError(
            f"Dataset inventory not found: {INVENTORY_FILE}"
        )

    with INVENTORY_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)
        documents = [
            row for row in reader
            if row and row.get("document_id")
        ]

    report_rows = []
    total_documents = len(documents)

    with JSONL_OUTPUT.open("w", encoding="utf-8") as output_file:

        for index, document in enumerate(documents, start=1):
            document_id = document["document_id"].strip()
            document_name = document["document_name"].strip()
            filename = document["filename"].strip()

            pdf_path = RAW_DATA_DIR / filename

            print(
                f"\n[{index}/{total_documents}] "
                f"Processing: {document_name}"
            )

            total_pages = 0
            pages_with_text = 0
            native_pages = 0
            ocr_pages = 0
            empty_pages = 0
            total_characters = 0
            errors = []

            if not pdf_path.exists():
                error_message = f"PDF not found: {filename}"
                print(f"ERROR: {error_message}")

                report_rows.append({
                    "document_id": document_id,
                    "document_name": document_name,
                    "filename": filename,
                    "total_pages": 0,
                    "pages_with_text": 0,
                    "native_text_pages": 0,
                    "ocr_pages": 0,
                    "empty_pages": 0,
                    "total_characters": 0,
                    "status": "FILE_NOT_FOUND",
                    "errors": error_message,
                })
                continue

            try:
                with pymupdf.open(pdf_path) as pdf:
                    total_pages = len(pdf)

                    for page_index, page in enumerate(pdf):
                        page_number = page_index + 1
                        character_count = 0

                        try:
                            text, source_type, extraction_error = (
                                extract_page_text(page)
                            )

                            if extraction_error:
                                errors.append(
                                    f"Page {page_number}: "
                                    f"{extraction_error}"
                                )

                            character_count = len(text)

                            if character_count > 0:
                                pages_with_text += 1
                                total_characters += character_count

                                if source_type == "ocr":
                                    ocr_pages += 1
                                else:
                                    native_pages += 1
                            else:
                                empty_pages += 1

                            record = {
                                "document_id": document_id,
                                "document_name": document_name,
                                "filename": filename,
                                "page_number": page_number,
                                "text": text,
                                "character_count": character_count,
                                "source_type": source_type,
                            }

                        except Exception as error:
                            empty_pages += 1
                            error_message = (
                                f"Page {page_number}: {error}"
                            )
                            errors.append(error_message)

                            record = {
                                "document_id": document_id,
                                "document_name": document_name,
                                "filename": filename,
                                "page_number": page_number,
                                "text": "",
                                "character_count": 0,
                                "source_type": "error",
                            }

                        output_file.write(
                            json.dumps(record, ensure_ascii=False)
                            + "\n"
                        )

                        print(
                            f"  Page {page_number}/{total_pages}: "
                            f"{character_count if 'character_count' in locals() else 0} "
                            f"characters"
                        )

                if pages_with_text == total_pages and total_pages > 0:
                    status = "SUCCESS"
                elif pages_with_text > 0:
                    status = "PARTIAL"
                else:
                    status = "FAILED"

            except Exception as error:
                errors.append(str(error))
                status = "FAILED"

            report_rows.append({
                "document_id": document_id,
                "document_name": document_name,
                "filename": filename,
                "total_pages": total_pages,
                "pages_with_text": pages_with_text,
                "native_text_pages": native_pages,
                "ocr_pages": ocr_pages,
                "empty_pages": empty_pages,
                "total_characters": total_characters,
                "status": status,
                "errors": " | ".join(errors),
            })

            print(
                f"Result: {status} | "
                f"Native: {native_pages} | "
                f"OCR: {ocr_pages} | "
                f"Empty: {empty_pages} | "
                f"Characters: {total_characters}"
            )

    report_fields = [
        "document_id",
        "document_name",
        "filename",
        "total_pages",
        "pages_with_text",
        "native_text_pages",
        "ocr_pages",
        "empty_pages",
        "total_characters",
        "status",
        "errors",
    ]

    with REPORT_OUTPUT.open(
        "w", encoding="utf-8", newline=""
    ) as report_file:
        writer = csv.DictWriter(
            report_file,
            fieldnames=report_fields,
        )
        writer.writeheader()
        writer.writerows(report_rows)

    print("\nExtraction process completed.")
    print(f"Extracted pages: {JSONL_OUTPUT}")
    print(f"Extraction report: {REPORT_OUTPUT}")


if __name__ == "__main__":
    main()
