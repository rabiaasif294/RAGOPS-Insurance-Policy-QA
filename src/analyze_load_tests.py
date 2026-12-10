
import csv
import json
import logging

from datetime import datetime, timezone
from pathlib import Path


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIRECTORY = (
    PROJECT_ROOT / "results" / "load_tests"
)

OUTPUT_JSON = (
    RESULTS_DIRECTORY / "performance_analysis.json"
)

OUTPUT_MARKDOWN = (
    RESULTS_DIRECTORY / "performance_analysis.md"
)


# ==================================================
# 2. LOGGING
# ==================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("ragops.load_analysis")


# ==================================================
# 3. CSV UTILITIES
# ==================================================

def parse_number(value):
    """Convert a CSV value to a number safely."""

    if value is None:
        return None

    value = str(value).strip()

    if not value or value.upper() == "N/A":
        return None

    try:
        number = float(value)

        if number.is_integer():
            return int(number)

        return number

    except (ValueError, TypeError):
        return None


def find_aggregate_row(rows):
    """Find Locust's aggregated statistics row."""

    if not rows:
        return None

    for row in rows:

        name = str(row.get("Name", "")).strip().lower()

        request_type = str(
            row.get("Type", "")
        ).strip().lower()

        if (
            name in ("aggregated", "aggregate", "total")
            or request_type in ("aggregated", "aggregate")
        ):
            return row

    # Fallback: use the row with the highest request count.
    return max(
        rows,
        key=lambda row: (
            parse_number(row.get("Request Count")) or 0
        ),
    )


def read_failure_report(path):
    """Read Locust failure details."""

    if not path.exists():
        return []

    failures = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            failures.append({
                "method": row.get("Method"),
                "name": row.get("Name"),
                "error": row.get("Error"),
                "occurrences": (
                    parse_number(row.get("Occurrences")) or 0
                ),
            })

    return failures


# ==================================================
# 4. READ LOCUST STATISTICS
# ==================================================

def analyze_test(test_name, file_prefix):
    """Analyze one Locust load-test run."""

    stats_path = (
        RESULTS_DIRECTORY
        / f"{file_prefix}_stats.csv"
    )

    failures_path = (
        RESULTS_DIRECTORY
        / f"{file_prefix}_failures.csv"
    )

    html_path = (
        RESULTS_DIRECTORY
        / f"{file_prefix}.html"
    )

    json_path = (
        RESULTS_DIRECTORY
        / f"{file_prefix}.json"
    )

    if not stats_path.exists():

        logger.warning(
            "Statistics file not found: %s",
            stats_path,
        )

        return {
            "test_name": test_name,
            "available": False,
            "reason": "Locust statistics CSV not found.",
        }

    with stats_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        rows = list(csv.DictReader(file))

    aggregate = find_aggregate_row(rows)

    if aggregate is None:
        raise ValueError(
            f"No statistics rows found in {stats_path}"
        )

    request_count = (
        parse_number(aggregate.get("Request Count")) or 0
    )

    failure_count = (
        parse_number(aggregate.get("Failure Count")) or 0
    )

    failure_rate = (
        failure_count / request_count * 100
        if request_count > 0
        else 0.0
    )

    failures = read_failure_report(
        failures_path
    )

    result = {
        "test_name": test_name,
        "available": True,

        "request_count": request_count,
        "failure_count": failure_count,
        "failure_rate_percent": round(failure_rate, 2),

        "average_response_time_ms": parse_number(
            aggregate.get("Average Response Time")
        ),

        "median_response_time_ms": parse_number(
            aggregate.get("Median Response Time")
        ),

        "minimum_response_time_ms": parse_number(
            aggregate.get("Min Response Time")
        ),

        "maximum_response_time_ms": parse_number(
            aggregate.get("Max Response Time")
        ),

        "p95_response_time_ms": parse_number(
            aggregate.get("95%")
        ),

        "p99_response_time_ms": parse_number(
            aggregate.get("99%")
        ),

        "requests_per_second": parse_number(
            aggregate.get("Requests/s")
        ),

        "failures_per_second": parse_number(
            aggregate.get("Failures/s")
        ),

        "failure_details": failures,

        "reports": {
            "statistics_csv": stats_path.name,
            "failure_csv": (
                failures_path.name
                if failures_path.exists()
                else None
            ),
            "html_report_available": html_path.exists(),
            "json_report_available": json_path.exists(),
        },
    }

    return result


# ==================================================
# 5. BUILD PERFORMANCE COMPARISON
# ==================================================

def build_analysis():

    logger.info("Starting load-test report analysis.")

    if not RESULTS_DIRECTORY.exists():
        raise FileNotFoundError(
            "Load-test results directory does not exist."
        )

    tests = [
        (
            "API Health Baseline",
            "health_baseline",
        ),
        (
            "RAG Query Baseline",
            "rag_baseline",
        ),
    ]

    results = []

    for test_name, prefix in tests:

        logger.info(
            "Analyzing: %s",
            test_name,
        )

        result = analyze_test(
            test_name,
            prefix,
        )

        results.append(result)

    if not any(
        result["available"]
        for result in results
    ):
        raise FileNotFoundError(
            "No valid Locust statistics reports were found."
        )

    return {
        "project": "RAGOps Insurance Policy QA",
        "report_generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "tests": results,

        "interpretation_notes": [
            "Health tests do not call Gemini.",
            "RAG test latency includes retrieval and answer generation.",
            "Gemini quota failures are provider-related failures.",
            "A small test is a baseline, not a capacity guarantee.",
        ],
    }


# ==================================================
# 6. GENERATE MARKDOWN REPORT
# ==================================================

def generate_markdown_report(analysis):

    lines = [
        "# RAGOps Performance Analysis",
        "",
        f"Generated: {analysis['report_generated_at']}",
        "",
        "## Performance Summary",
        "",
        "| Metric | API Health | RAG Query |",
        "|---|---:|---:|",
    ]

    metric_mapping = [
        ("Total requests", "request_count"),
        ("Failed requests", "failure_count"),
        ("Failure rate (%)", "failure_rate_percent"),
        ("Average latency (ms)", "average_response_time_ms"),
        ("Median latency (ms)", "median_response_time_ms"),
        ("p95 latency (ms)", "p95_response_time_ms"),
        ("p99 latency (ms)", "p99_response_time_ms"),
        ("Minimum latency (ms)", "minimum_response_time_ms"),
        ("Maximum latency (ms)", "maximum_response_time_ms"),
        ("Requests per second", "requests_per_second"),
    ]

    health = analysis["tests"][0]
    rag = analysis["tests"][1]

    for label, key in metric_mapping:

        health_value = (
            health.get(key, "Unavailable")
            if health.get("available")
            else "Unavailable"
        )

        rag_value = (
            rag.get(key, "Unavailable")
            if rag.get("available")
            else "Unavailable"
        )

        lines.append(
            f"| {label} | {health_value} | {rag_value} |"
        )

    lines.extend([
        "",
        "## Recorded Failures",
        "",
    ])

    for test in analysis["tests"]:

        lines.append(
            f"### {test['test_name']}"
        )

        if not test["available"]:
            lines.append(
                "Statistics report unavailable."
            )
            lines.append("")
            continue

        if not test["failure_details"]:
            lines.append(
                "No individual failures recorded."
            )

        else:

            for failure in test["failure_details"]:

                lines.append(
                    f"- {failure['name']}: "
                    f"{failure['error']} "
                    f"(occurrences: {failure['occurrences']})"
                )

        lines.append("")

    lines.extend([
        "## Interpretation",
        "",
        "- Health endpoint performance measures API and Qdrant health checks.",
        "- RAG endpoint performance includes embedding, retrieval and Gemini generation.",
        "- p95 and p99 indicate slower-tail request latency.",
        "- Provider rate limits should be distinguished from infrastructure errors.",
        "- These results are initial baselines, not guaranteed production capacity.",
        "",
    ])

    OUTPUT_MARKDOWN.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ==================================================
# 7. SAVE AND DISPLAY ANALYSIS
# ==================================================

def main():

    analysis = build_analysis()

    RESULTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            analysis,
            file,
            indent=4,
            ensure_ascii=False,
        )

    generate_markdown_report(
        analysis
    )

    print("\n" + "=" * 70)
    print("RAGOPS LOAD TEST PERFORMANCE ANALYSIS")
    print("=" * 70)

    for test in analysis["tests"]:

        print(
            "\nTest:",
            test["test_name"],
        )

        if not test["available"]:
            print("Report unavailable.")
            continue

        print(
            "Total requests:",
            test["request_count"],
        )

        print(
            "Failed requests:",
            test["failure_count"],
        )

        print(
            "Failure rate:",
            f"{test['failure_rate_percent']}%",
        )

        print(
            "Average latency:",
            test["average_response_time_ms"],
            "ms",
        )

        print(
            "Median latency:",
            test["median_response_time_ms"],
            "ms",
        )

        print(
            "p95 latency:",
            test["p95_response_time_ms"],
            "ms",
        )

        print(
            "p99 latency:",
            test["p99_response_time_ms"],
            "ms",
        )

        print(
            "Throughput:",
            test["requests_per_second"],
            "requests/second",
        )

    print("\nGenerated reports:")
    print(OUTPUT_JSON)
    print(OUTPUT_MARKDOWN)

    print("\n" + "=" * 70)
    print("PERFORMANCE ANALYSIS COMPLETED")
    print("=" * 70)


# ==================================================
# SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
