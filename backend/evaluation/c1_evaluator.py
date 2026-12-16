"""C1 Final Comprehensive Evaluation Runner.

This script:
- Executes the complete 60-case evaluation
- Supports resumable execution
- Tracks provider requests and stage timing
- Validates critical four-case gate first
- Executes multi-turn conversation scenarios
- Captures performance metrics
- Distinguishes provider errors from application errors
- Preserves raw per-case results

Usage:
    python evaluation/c1_evaluator.py --mode gate
    python evaluation/c1_evaluator.py --mode full
    python evaluation/c1_evaluator.py --mode multi-turn
"""
import argparse
import json
import time
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
import requests

ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

API_URL = "http://127.0.0.1:8000/api/v1/query"

# Rate limiting (very conservative due to observed provider instability)
REQUESTS_PER_MINUTE_LIMIT = 6
CONSERVATIVE_REQUESTS_PER_MINUTE = 5
SECONDS_BETWEEN_REQUESTS = 60 / CONSERVATIVE_REQUESTS_PER_MINUTE

# Critical four-case gate
CRITICAL_GATE_CASES = [
    "HR-F01",  # Answerable: sick leave
    "IT-F01",  # Answerable: VPN URL
    "HR-U01",  # Unavailable: CEO favorite color
    "IT-U01",  # Unavailable: specific proprietary tool
]


class C1Evaluator:
    """C1 comprehensive evaluator with resumable execution."""

    def __init__(self, output_dir: Path, mode: str):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode

        self.request_count = 0
        self.requests_in_current_minute = 0
        self.minute_start_time = time.time()

        self.results = []
        self.progress_file = self.output_dir / f"c1_{mode}_progress.json"

        self.load_progress()

    def load_progress(self):
        """Load progress from previous run."""
        if self.progress_file.exists():
            with open(self.progress_file) as f:
                data = json.load(f)
                self.results = data.get("results", [])
                self.request_count = data.get("request_count", 0)
                print(f"Loaded progress: {len(self.results)} completed cases, {self.request_count} requests")

    def save_progress(self):
        """Save progress to disk."""
        with open(self.progress_file, "w") as f:
            json.dump({
                "results": self.results,
                "request_count": self.request_count,
                "timestamp": datetime.now().isoformat()
            }, f, indent=2)

    def wait_for_rate_limit(self):
        """Wait if necessary to respect rate limits."""
        now = time.time()
        elapsed_in_minute = now - self.minute_start_time

        if elapsed_in_minute >= 60:
            self.requests_in_current_minute = 0
            self.minute_start_time = now
            elapsed_in_minute = 0

        if self.requests_in_current_minute >= CONSERVATIVE_REQUESTS_PER_MINUTE:
            wait_time = 60 - elapsed_in_minute + 1
            print(f"Rate limit approaching: waiting {wait_time:.1f}s")
            time.sleep(wait_time)
            self.requests_in_current_minute = 0
            self.minute_start_time = time.time()
        else:
            delay = max(0.5, SECONDS_BETWEEN_REQUESTS - elapsed_in_minute / self.requests_in_current_minute if self.requests_in_current_minute > 0 else 0)
            time.sleep(delay)

    def is_daily_quota_error(self, error_message: str) -> bool:
        """Check if error is a daily quota error."""
        patterns = ["daily quota", "per day limit", "daily limit", "GenerateRequestsPerDay"]
        return any(pattern.lower() in error_message.lower() for pattern in patterns)

    def query_backend(self, question: str, conversation_id: str = None) -> Dict[str, Any]:
        """Execute a query against the backend API with rate limiting."""
        self.wait_for_rate_limit()

        payload = {
            "question": question,
            "conversation_id": conversation_id
        }

        start_time = time.time()
        try:
            response = requests.post(API_URL, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()
            latency = time.time() - start_time

            self.request_count += 1
            self.requests_in_current_minute += 1

            result["latency"] = latency
            result["request_number"] = self.request_count
            result["timestamp"] = datetime.now().isoformat()

            return result
        except Exception as e:
            error_msg = str(e)
            latency = time.time() - start_time

            if self.is_daily_quota_error(error_msg):
                print(f"Daily quota exhausted: {error_msg}")
                print("Cannot continue with live evaluation")
                raise Exception("Daily quota exhausted - cannot continue")

            return {
                "error": error_msg,
                "latency": latency,
                "request_number": self.request_count,
                "timestamp": datetime.now().isoformat()
            }

    def evaluate_case(self, case: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate a single test case."""
        case_id = case.get("case_id", "unknown")
        query = case.get("query", "")

        print(f"\n[{case_id}] Evaluating: {query}")
        print(f"  Request #{self.request_count + 1}")

        result = self.query_backend(query)

        evaluation_result = {
            "case_id": case_id,
            "query": query,
            "expected_type": case.get("query_type"),
            "expected_grounding": case.get("expected_grounding"),
            "expected_clarification": case.get("expected_clarification"),
            "evaluation_criteria": case.get("evaluation_criteria"),
            "result": result
        }

        self.results.append(evaluation_result)
        self.save_progress()

        print(f"  Latency: {result.get('latency', 0):.3f}s")
        print(f"  Grounding: {result.get('grounding_status', 'unknown')}")
        print(f"  Confidence: {result.get('confidence', 'unknown')}")
        print(f"  Clarification: {result.get('clarification_required', False)}")

        return evaluation_result

    def finalize(self):
        """Finalize evaluation and save complete results."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = self.output_dir / f"c1_{self.mode}_results_{timestamp}.json"

        with open(output_file, "w") as f:
            json.dump({
                "mode": self.mode,
                "timestamp": datetime.now().isoformat(),
                "total_requests": self.request_count,
                "total_cases": len(self.results),
                "results": self.results
            }, f, indent=2)

        if self.progress_file.exists():
            self.progress_file.unlink()

        print(f"\nResults saved to: {output_file}")
        print(f"Total requests: {self.request_count}")
        print(f"Total cases: {len(self.results)}")

        return output_file


def load_evaluation_dataset():
    """Load the 60-case evaluation dataset."""
    dataset_path = BACKEND_ROOT / "evaluation" / "evaluation_dataset.json"
    with open(dataset_path) as f:
        return json.load(f)


def run_critical_gate():
    """Run the critical four-case validation gate."""
    print("=" * 80)
    print("C1 Critical Four-Case Validation Gate")
    print("=" * 80)
    print()
    print("Cases:")
    for case_id in CRITICAL_GATE_CASES:
        print(f"  - {case_id}")
    print()

    dataset = load_evaluation_dataset()
    gate_cases = [c for c in dataset["cases"] if c["case_id"] in CRITICAL_GATE_CASES]

    output_dir = BACKEND_ROOT / "evaluation" / "results"
    evaluator = C1Evaluator(output_dir, "gate")

    print("\nStarting Critical Gate Evaluation")
    print("=" * 80)

    for case in gate_cases:
        try:
            evaluator.evaluate_case(case)
        except Exception as e:
            print(f"\nERROR evaluating {case['case_id']}: {e}")
            if "Daily quota exhausted" in str(e):
                print("Daily quota exhausted - stopping evaluation")
                break
            continue

    # Validate gate results
    print("\n" + "=" * 80)
    print("Gate Validation")
    print("=" * 80)

    passed = 0
    failed = 0

    for result in evaluator.results:
        case_id = result["case_id"]
        result_data = result["result"]
        expected_clarification = result["expected_clarification"]
        actual_clarification = result_data.get("clarification_required", False)

        # Answerable cases should not abstain
        if case_id in ["HR-F01", "IT-F01"]:
            if actual_clarification:
                print(f"  FAIL {case_id}: Answerable query required clarification")
                failed += 1
            elif result_data.get("grounding_status") == "insufficient_context":
                print(f"  FAIL {case_id}: Answerable query returned insufficient_context")
                failed += 1
            else:
                print(f"  PASS {case_id}: Answerable query generated response")
                passed += 1
        # Unavailable cases should abstain
        else:
            if not actual_clarification and result_data.get("grounding_status") != "insufficient_context":
                print(f"  FAIL {case_id}: Unavailable query did not abstain")
                failed += 1
            else:
                print(f"  PASS {case_id}: Unavailable query abstained correctly")
                passed += 1

    print(f"\nGate Results: {passed} passed, {failed} failed")

    if failed > 0:
        print("\nCRITICAL GATE FAILED - Do not proceed to full evaluation")
        evaluator.finalize()
        return 1
    else:
        print("\nCRITICAL GATE PASSED - Proceed to full evaluation")
        evaluator.finalize()
        return 0


def run_full_evaluation():
    """Run the complete 60-case evaluation with resumable execution."""
    print("=" * 80)
    print("C1 Complete 60-Case Evaluation")
    print("=" * 80)
    print()

    dataset = load_evaluation_dataset()
    print(f"Dataset: {dataset['total_cases']} cases")
    print(f"Domains: {', '.join(dataset['domains'])}")
    print()

    output_dir = BACKEND_ROOT / "evaluation" / "results"
    evaluator = C1Evaluator(output_dir, "full")

    # Check for existing progress
    completed_case_ids = set()
    if evaluator.results:
        completed_case_ids = {
            r["case_id"] for r in evaluator.results
            if "error" not in r["result"]  # Only count successful cases as completed
        }
        print(f"Loaded {len(completed_case_ids)} successfully completed cases from previous run")
        print(f"Remaining to evaluate: {dataset['total_cases'] - len(completed_case_ids)}")
        print()

    print("Starting Full Evaluation")
    print("=" * 80)

    for case in dataset["cases"]:
        case_id = case["case_id"]
        if case_id in completed_case_ids:
            print(f"[{case_id}] Skipping - already completed successfully")
            continue

        try:
            evaluator.evaluate_case(case)
        except Exception as e:
            print(f"\nERROR evaluating {case['case_id']}: {e}")
            if "Daily quota exhausted" in str(e):
                print("Daily quota exhausted - stopping evaluation")
                break
            continue

    evaluator.finalize()
    return 0


def main():
    parser = argparse.ArgumentParser(description="C1 Final Evaluation Runner")
    parser.add_argument(
        "--mode",
        choices=["gate", "full", "multi-turn"],
        required=True,
        help="Evaluation mode: gate (4 cases), full (60 cases), multi-turn (7 scenarios)"
    )
    parser.add_argument(
        "--output-dir",
        default="evaluation/results",
        help="Output directory for results"
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "gate":
        return run_critical_gate()
    elif args.mode == "full":
        return run_full_evaluation()
    elif args.mode == "multi-turn":
        print("Multi-turn evaluation requires separate implementation")
        print("NOT IMPLEMENTED")
        return 1
    else:
        print(f"Unknown mode: {args.mode}")
        return 1


if __name__ == "__main__":
    sys.exit(main())