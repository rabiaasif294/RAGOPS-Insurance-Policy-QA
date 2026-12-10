
import asyncio
import csv
import json
import logging
import sys

from datetime import datetime, timezone
from pathlib import Path
from statistics import mean


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ==================================================
# 2. PROJECT IMPORTS
# ==================================================

from config.settings import get_settings
from config.embedding_config import load_embedding_model
from config.qdrant_config import create_qdrant_client
from config.gemini_config import create_gemini_client

from rag_pipeline import (
    retrieve_policy_chunks,
    build_context,
    generate_answer,
)

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)


# ==================================================
# 3. LOGGING CONFIGURATION
# ==================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("ragops.evaluation")


# ==================================================
# 4. FILE CONFIGURATION
# ==================================================

DATASET_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "evaluation_dataset.json"
)

REPORT_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "evaluation"
)


# ==================================================
# 5. EVALUATION METRIC CONFIGURATION
# ==================================================

METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


# ==================================================
# 6. LOAD AND VALIDATE EVALUATION DATASET
# ==================================================

def load_evaluation_dataset():
    """Load and validate manually curated evaluation cases."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        dataset = json.load(file)

    test_cases = dataset.get("test_cases", [])

    if not isinstance(test_cases, list) or not test_cases:
        raise ValueError(
            "The evaluation dataset contains no test cases."
        )

    seen_ids = set()

    for index, case in enumerate(test_cases, start=1):

        required_fields = (
            "id",
            "question",
            "reference",
        )

        for field in required_fields:

            if not case.get(field):
                raise ValueError(
                    f"Test case {index} is missing '{field}'."
                )

        case_id = case["id"]

        if case_id in seen_ids:
            raise ValueError(
                f"Duplicate evaluation ID: {case_id}"
            )

        seen_ids.add(case_id)

        top_k = case.get("top_k", 5)

        if not isinstance(top_k, int) or not 1 <= top_k <= 10:
            raise ValueError(
                f"Invalid top_k in test case {case_id}."
            )

    return dataset, test_cases


# ==================================================
# 7. EXECUTE THE EXISTING RAG PIPELINE
# ==================================================

def generate_evaluation_samples(test_cases, settings):
    """
    Run the actual retrieval and answer-generation pipeline
    for every evaluation question.
    """

    logger.info("Loading embedding model...")

    embedding_model = load_embedding_model()

    logger.info("Embedding model loaded.")

    qdrant_client = None
    gemini_client = None

    evaluation_samples = []

    try:

        logger.info("Connecting to Qdrant...")

        qdrant_client = create_qdrant_client()

        collection_info = qdrant_client.get_collection(
            settings.qdrant_collection
        )

        if collection_info.status.value != "green":
            raise RuntimeError(
                "Qdrant collection is not healthy."
            )

        gemini_client = create_gemini_client()

        for index, case in enumerate(test_cases, start=1):

            case_id = case["id"]
            question = case["question"]

            logger.info(
                "Processing evaluation case %s/%s: %s",
                index,
                len(test_cases),
                case_id,
            )

            sample = {
                "id": case_id,
                "question": question,
                "reference": case["reference"],
                "expected_document_id": case.get(
                    "expected_document_id"
                ),
                "expected_pages": case.get(
                    "expected_pages",
                    [],
                ),
                "reference_verified": case.get(
                    "reference_verified",
                    False,
                ),
                "answer": None,
                "model_used": None,
                "contexts": [],
                "sources": [],
                "retrieved_count": 0,
                "expected_document_retrieved": False,
                "generation_status": "failed",
                "generation_error": None,
                "scores": {
                    metric: None
                    for metric in METRIC_NAMES
                },
                "metric_errors": {},
            }

            try:

                # ----------------------------------
                # Retrieve policy chunks
                # ----------------------------------

                retrieved_chunks = retrieve_policy_chunks(
                    question=question,
                    embedding_model=embedding_model,
                    qdrant_client=qdrant_client,
                    collection_name=settings.qdrant_collection,
                    top_k=case.get("top_k", 5),
                )

                sample["retrieved_count"] = len(
                    retrieved_chunks
                )

                sample["contexts"] = [
                    chunk.payload["text"]
                    for chunk in retrieved_chunks
                    if chunk.payload
                    and chunk.payload.get("text")
                ]

                # ----------------------------------
                # Build source metadata
                # ----------------------------------

                _, sources = build_context(
                    retrieved_chunks
                )

                sample["sources"] = sources

                retrieved_document_ids = [
                    source["document_id"]
                    for source in sources
                ]

                expected_document = (
                    sample["expected_document_id"]
                )

                if expected_document:

                    sample["expected_document_retrieved"] = (
                        expected_document
                        in retrieved_document_ids
                    )

                # ----------------------------------
                # Handle no retrieved evidence
                # ----------------------------------

                if not sample["contexts"]:

                    sample["generation_status"] = (
                        "no_relevant_context"
                    )

                    sample["answer"] = (
                        "The available policy documents "
                        "do not contain sufficient relevant "
                        "information to answer this question."
                    )

                    logger.warning(
                        "No relevant context retrieved for %s.",
                        case_id,
                    )

                    evaluation_samples.append(sample)
                    continue

                # ----------------------------------
                # Build labelled context
                # ----------------------------------

                context, _ = build_context(
                    retrieved_chunks
                )

                # ----------------------------------
                # Generate answer with model fallback
                # ----------------------------------

                answer, model_used = generate_answer(
                    question=question,
                    context=context,
                    gemini_client=gemini_client,
                    model_name=settings.gemini_model,
                    fallback_model_name=(
                        settings.gemini_fallback_model
                    ),
                    return_model=True,
                )

                sample["answer"] = answer
                sample["model_used"] = model_used
                sample["generation_status"] = "success"

                logger.info(
                    "Generated answer for %s using %s.",
                    case_id,
                    model_used,
                )

            except Exception as error:

                sample["generation_status"] = "failed"

                sample["generation_error"] = (
                    f"{type(error).__name__}: {str(error)}"
                )

                logger.exception(
                    "Evaluation generation failed for %s.",
                    case_id,
                )

            evaluation_samples.append(sample)

    finally:

        if qdrant_client is not None:
            qdrant_client.close()

        if gemini_client is not None:

            close_method = getattr(
                gemini_client,
                "close",
                None,
            )

            if callable(close_method):

                try:
                    close_method()

                except Exception:
                    logger.exception(
                        "Error closing Gemini client."
                    )

    return evaluation_samples


# ==================================================
# 8. INITIALIZE RAGAS EVALUATION METRICS
# ==================================================

def create_evaluation_metrics(settings):
    """Create the Ragas evaluator and metric instances."""

    # Use the fallback model as evaluator by default.
    # This keeps evaluation independent of the potentially
    # rate-limited primary generation model.

    evaluator_model = (
        settings.gemini_fallback_model
        or settings.gemini_model
    )

    logger.info(
        "Initializing Ragas judge model: %s",
        evaluator_model,
    )

    evaluator_client = create_gemini_client()

    evaluator_llm = llm_factory(
        evaluator_model,
        provider="google",
        client=evaluator_client,
    )

    # Use the same local embedding model as retrieval.
    evaluator_embeddings = HuggingFaceEmbeddings(
        model=settings.embedding_model,
        device="cpu",
        normalize_embeddings=True,
    )

    metrics = {
        "faithfulness": Faithfulness(
            llm=evaluator_llm
        ),

        "answer_relevancy": AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        ),

        "context_precision": ContextPrecision(
            llm=evaluator_llm
        ),

        "context_recall": ContextRecall(
            llm=evaluator_llm
        ),
    }

    return evaluator_client, metrics


# ==================================================
# 9. SCORE EACH EVALUATION SAMPLE
# ==================================================

async def score_evaluation_samples(
    samples,
    metrics,
):
    """
    Calculate Ragas metrics sequentially.

    Sequential evaluation helps limit API request bursts
    and makes failures easier to diagnose.
    """

    for sample in samples:

        if (
            sample["generation_status"] != "success"
            or not sample["answer"]
            or not sample["contexts"]
        ):

            continue

        case_id = sample["id"]

        logger.info(
            "Scoring evaluation case: %s",
            case_id,
        )

        metric_inputs = {
            "faithfulness": {
                "user_input": sample["question"],
                "response": sample["answer"],
                "retrieved_contexts": sample["contexts"],
            },

            "answer_relevancy": {
                "user_input": sample["question"],
                "response": sample["answer"],
            },

            "context_precision": {
                "user_input": sample["question"],
                "reference": sample["reference"],
                "retrieved_contexts": sample["contexts"],
            },

            "context_recall": {
                "user_input": sample["question"],
                "reference": sample["reference"],
                "retrieved_contexts": sample["contexts"],
            },
        }

        for metric_name, metric in metrics.items():

            try:

                result = await metric.ascore(
                    **metric_inputs[metric_name]
                )

                sample["scores"][metric_name] = (
                    float(result.value)
                    if result.value is not None
                    else None
                )

                logger.info(
                    "%s | %s = %s",
                    case_id,
                    metric_name,
                    sample["scores"][metric_name],
                )

            except Exception as error:

                sample["scores"][metric_name] = None

                sample["metric_errors"][metric_name] = (
                    f"{type(error).__name__}: {str(error)}"
                )

                logger.exception(
                    "Metric %s failed for %s.",
                    metric_name,
                    case_id,
                )

    return samples


# ==================================================
# 10. BUILD EVALUATION SUMMARY
# ==================================================

def build_summary(
    dataset,
    samples,
):
    """Calculate overall metric averages."""

    metric_summary = {}

    for metric_name in METRIC_NAMES:

        valid_scores = [
            sample["scores"][metric_name]
            for sample in samples
            if sample["scores"][metric_name] is not None
        ]

        metric_summary[metric_name] = {
            "average_score": (
                round(mean(valid_scores), 4)
                if valid_scores
                else None
            ),
            "successful_samples": len(valid_scores),
        }

    total_cases = len(samples)

    successful_generations = sum(
        sample["generation_status"] == "success"
        for sample in samples
    )

    expected_doc_cases = [
        sample
        for sample in samples
        if sample["expected_document_id"]
    ]

    expected_doc_hits = sum(
        sample["expected_document_retrieved"]
        for sample in expected_doc_cases
    )

    return {
        "dataset_name": dataset.get(
            "dataset_name",
            "UBL Insurance RAG Evaluation",
        ),

        "dataset_version": dataset.get(
            "version",
            "1.0",
        ),

        "run_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_test_cases": total_cases,

        "successful_generations": successful_generations,

        "failed_generations": (
            total_cases - successful_generations
        ),

        "reference_verified_cases": sum(
            sample["reference_verified"]
            for sample in samples
        ),

        "expected_document_retrieval": {
            "cases_with_expected_document": len(
                expected_doc_cases
            ),
            "expected_document_hits": expected_doc_hits,
        },

        "metrics": metric_summary,

        "evaluation_results": samples,
    }


# ==================================================
# 11. SAVE EVALUATION REPORTS
# ==================================================

def save_reports(summary):
    """Save JSON and CSV evaluation reports."""

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    json_path = (
        REPORT_DIRECTORY
        / f"ragas_summary_{run_timestamp}.json"
    )

    csv_path = (
        REPORT_DIRECTORY
        / f"ragas_details_{run_timestamp}.csv"
    )

    # ----------------------------------------------
    # Save JSON summary
    # ----------------------------------------------

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # ----------------------------------------------
    # Save CSV details
    # ----------------------------------------------

    fieldnames = [
        "id",
        "question",
        "reference",
        "answer",
        "model_used",
        "retrieved_count",
        "expected_document_id",
        "expected_document_retrieved",
        "retrieved_document_ids",
        "retrieved_pages",
        "reference_verified",
        "generation_status",
        "generation_error",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "metric_errors",
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for sample in summary["evaluation_results"]:

            row = {
                "id": sample["id"],
                "question": sample["question"],
                "reference": sample["reference"],
                "answer": sample["answer"],
                "model_used": sample["model_used"],
                "retrieved_count": sample["retrieved_count"],
                "expected_document_id": sample[
                    "expected_document_id"
                ],
                "expected_document_retrieved": sample[
                    "expected_document_retrieved"
                ],
                "retrieved_document_ids": ", ".join(
                    source["document_id"]
                    for source in sample["sources"]
                ),
                "retrieved_pages": ", ".join(
                    str(source["page_number"])
                    for source in sample["sources"]
                ),
                "reference_verified": sample[
                    "reference_verified"
                ],
                "generation_status": sample[
                    "generation_status"
                ],
                "generation_error": sample[
                    "generation_error"
                ],
                "metric_errors": json.dumps(
                    sample["metric_errors"]
                ),
            }

            for metric_name in METRIC_NAMES:
                row[metric_name] = sample["scores"][
                    metric_name
                ]

            writer.writerow(row)

    logger.info("JSON report saved: %s", json_path)
    logger.info("CSV report saved: %s", csv_path)

    return json_path, csv_path


# ==================================================
# 12. DISPLAY FINAL SUMMARY
# ==================================================

def display_summary(summary):
    """Print evaluation results."""

    print("\n" + "=" * 70)
    print("RAGOPS INSURANCE POLICY - RAG EVALUATION")
    print("=" * 70)

    print(
        "\nTotal test cases:",
        summary["total_test_cases"],
    )

    print(
        "Successful generations:",
        summary["successful_generations"],
    )

    print(
        "Failed generations:",
        summary["failed_generations"],
    )

    print(
        "Human-verified references:",
        summary["reference_verified_cases"],
    )

    print("\nRAGAS METRICS")
    print("-" * 70)

    for metric_name, data in summary["metrics"].items():

        score = data["average_score"]

        display_score = (
            f"{score:.4f}"
            if score is not None
            else "N/A"
        )

        print(
            f"{metric_name:25s}: "
            f"{display_score} "
            f"({data['successful_samples']} samples)"
        )

    print("\nEXPECTED DOCUMENT RETRIEVAL")
    print("-" * 70)

    retrieval = summary[
        "expected_document_retrieval"
    ]

    print(
        "Expected document hits:",
        retrieval["expected_document_hits"],
        "/",
        retrieval["cases_with_expected_document"],
    )

    print("\nReports saved in:")
    print(REPORT_DIRECTORY)

    print("\n" + "=" * 70)
    print("RAG EVALUATION COMPLETED")
    print("=" * 70)


# ==================================================
# 13. MAIN EVALUATION WORKFLOW
# ==================================================

def main():

    logger.info("Starting RAG evaluation.")

    dataset, test_cases = load_evaluation_dataset()

    settings = get_settings()

    logger.info(
        "Loaded %s evaluation cases.",
        len(test_cases),
    )

    # ----------------------------------------------
    # Generate RAG outputs
    # ----------------------------------------------

    samples = generate_evaluation_samples(
        test_cases=test_cases,
        settings=settings,
    )

    # ----------------------------------------------
    # Initialize Ragas evaluator
    # ----------------------------------------------

    evaluator_client = None

    try:

        evaluator_client, metrics = (
            create_evaluation_metrics(settings)
        )

        # ------------------------------------------
        # Calculate metrics
        # ------------------------------------------

        samples = asyncio.run(
            score_evaluation_samples(
                samples=samples,
                metrics=metrics,
            )
        )

    finally:

        if evaluator_client is not None:

            close_method = getattr(
                evaluator_client,
                "close",
                None,
            )

            if callable(close_method):

                try:
                    close_method()

                except Exception:
                    logger.exception(
                        "Error closing evaluation client."
                    )

    # ----------------------------------------------
    # Build and save reports
    # ----------------------------------------------

    summary = build_summary(
        dataset=dataset,
        samples=samples,
    )

    save_reports(summary)

    display_summary(summary)


# ==================================================
# SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
