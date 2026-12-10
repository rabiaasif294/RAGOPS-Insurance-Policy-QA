
# RAGOps Load Testing

This folder contains Locust performance tests for the
RAGOps Insurance Policy QA API.

## Available scenarios

### 1. HealthUser

Tests GET /health.

Measures API and Qdrant health-check performance.
Does not call Gemini.

Recommended initial configuration:

- Users: 5
- Spawn rate: 1 user/second
- Duration: 60 seconds

### 2. RAGQueryUser

Tests POST /api/v1/query.

Measures the actual retrieval and answer-generation
pipeline, including Gemini model failover.

Each request can consume Gemini API quota.

Recommended initial configuration:

- Users: 1
- Spawn rate: 1 user/second
- Duration: 90 seconds
- Wait between requests: 25-30 seconds

Do not increase concurrency until provider quotas
and initial results have been reviewed.

## Run reports

Locust generates:

- Statistics CSV
- Statistics history CSV
- Failures CSV
- HTML report
- JSON report

Generated reports are stored under:

results/load_tests/

These reports should remain local and must not be
committed to the public repository.

## Performance interpretation

Review:

- Total requests
- Requests per second
- Average response time
- Median response time
- 95th percentile response time
- 99th percentile response time
- Failure count and failure rate

Health endpoint results and RAG endpoint results
must be interpreted separately.

Gemini rate limits and provider failures should be
reported separately from infrastructure bottlenecks.
