
import os
from itertools import cycle

from locust import HttpUser, between, task


# ==================================================
# 1. LOAD TEST CONFIGURATION
# ==================================================

API_HOST = os.getenv(
    "RAGOPS_API_HOST",
    "http://127.0.0.1:8000",
).rstrip("/")


# Questions used by the controlled RAG load test.
RAG_QUESTIONS = [
    "What payment options are available for home insurance premiums?",
    "What happens when a home insurance premium installment is not paid on time?",
    "What conditions apply to installment payments under the Home Insurance policy?",
]


# ==================================================
# 2. HEALTH CHECK LOAD TEST
# ==================================================

class HealthUser(HttpUser):
    """
    Test API and Qdrant health under concurrent requests.

    This scenario does not call Gemini.
    """

    host = API_HOST

    wait_time = between(1, 2)

    @task
    def check_api_health(self):

        with self.client.get(
            "/health",
            name="GET /health",
            catch_response=True,
            timeout=15,
        ) as response:

            if response.status_code != 200:
                response.failure(
                    f"Health endpoint returned HTTP "
                    f"{response.status_code}"
                )
                return

            try:
                payload = response.json()

            except ValueError:
                response.failure(
                    "Health endpoint returned invalid JSON."
                )
                return

            if payload.get("status") != "healthy":
                response.failure(
                    "API health status is not healthy."
                )
                return

            if payload.get("qdrant_status") != "green":
                response.failure(
                    "Qdrant collection is not green."
                )
                return

            if payload.get("points_count", 0) <= 0:
                response.failure(
                    "Qdrant collection has no stored points."
                )
                return

            response.success()


# ==================================================
# 3. RAG QUERY LOAD TEST
# ==================================================

class RAGQueryUser(HttpUser):
    """
    Test the actual insurance RAG question-answering API.

    Each request may consume Gemini API quota.

    Keep this scenario at one concurrent user initially.
    """

    host = API_HOST

    # Limit request frequency to reduce Gemini quota usage.
    wait_time = between(25, 30)

    def on_start(self):
        self.question_cycle = cycle(RAG_QUESTIONS)

    @task
    def submit_policy_question(self):

        question = next(self.question_cycle)

        request_body = {
            "question": question,
            "top_k": 5,
        }

        with self.client.post(
            "/api/v1/query",
            json=request_body,
            name="POST /api/v1/query",
            catch_response=True,
            timeout=110,
        ) as response:

            if response.status_code != 200:
                response.failure(
                    f"RAG API returned HTTP "
                    f"{response.status_code}"
                )
                return

            try:
                payload = response.json()

            except ValueError:
                response.failure(
                    "RAG API returned invalid JSON."
                )
                return

            status = payload.get("status")

            # Both outcomes represent valid API responses.
            # An insufficient-evidence response is not an
            # infrastructure failure.
            if status not in (
                "answered",
                "insufficient_evidence",
            ):
                response.failure(
                    f"Unexpected RAG response status: {status}"
                )
                return

            if status == "answered":

                if not payload.get("answer"):
                    response.failure(
                        "RAG API returned an empty answer."
                    )
                    return

                if not payload.get("model"):
                    response.failure(
                        "RAG API did not report the model used."
                    )
                    return

            response.success()
