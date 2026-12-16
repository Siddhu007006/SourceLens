"""Evaluation runner for M4.2 baseline measurement."""
import json
import time
import requests
from typing import Dict, List, Any
from datetime import datetime

API_BASE = "http://127.0.0.1:8000/api/v1"

class EvaluationRunner:
    def __init__(self):
        self.results = []
        self.start_time = datetime.now()

    def load_dataset(self, filepath: str) -> List[Dict]:
        with open(filepath, 'r') as f:
            data = json.load(f)
        return data['cases']

    def execute_case(self, case: Dict) -> Dict:
        """Execute a single evaluation case."""
        print(f"Executing {case['case_id']}: {case['query']}", flush=True)

        start = time.time()
        try:
            response = requests.post(
                f"{API_BASE}/query",
                json={
                    "question": case['query'],
                    "conversation_id": None,
                    "include_transparency": True
                },
                timeout=120
            )
            duration = time.time() - start

            if response.status_code == 200:
                result = response.json()
                return {
                    "case_id": case['case_id'],
                    "query": case['query'],
                    "expected": case,
                    "actual": {
                        "status": "success",
                        "response": result,
                        "duration_ms": duration * 1000,
                        "classification": result.get("query_type"),
                        "confidence": result.get("confidence"),
                        "grounding": result.get("grounding_status"),
                        "citations_count": len(result.get("citations", [])),
                        "numeric_confidence": result.get("answer_confidence_score"),
                        "clarification_required": result.get("clarification_required"),
                        "transparency": result.get("transparency")
                    }
                }
            else:
                return {
                    "case_id": case['case_id'],
                    "query": case['query'],
                    "expected": case,
                    "actual": {
                        "status": "error",
                        "error": response.text,
                        "duration_ms": duration * 1000
                    }
                }
        except Exception as e:
            duration = time.time() - start
            return {
                "case_id": case['case_id'],
                "query": case['query'],
                "expected": case,
                "actual": {
                    "status": "exception",
                    "error": str(e),
                    "duration_ms": duration * 1000
                }
            }

    def evaluate_classification(self, result: Dict) -> bool:
        """Check if classification matches expected."""
        expected = result['expected']['expected_classification']
        actual = result['actual'].get('classification')
        return expected == actual or (expected in str(actual).lower() if actual else False)

    def evaluate_grounding(self, result: Dict) -> bool:
        """Check if grounding matches expected."""
        expected = result['expected']['expected_grounding']
        actual = result['actual'].get('grounding')
        return expected == actual

    def evaluate_abstention(self, result: Dict) -> bool:
        """Check if abstention matches expected."""
        expected_abstention = result['expected'].get('expected_abstention', False)
        actual_grounding = result['actual'].get('grounding')
        # If expected to abstain, grounding should be insufficient_context or unsupported
        if expected_abstention:
            return actual_grounding in ['insufficient_context', 'unsupported']
        return True

    def calculate_metrics(self) -> Dict:
        """Calculate aggregate metrics from results."""
        total = len(self.results)
        successful = sum(1 for r in self.results if r['actual']['status'] == 'success')
        classification_correct = sum(1 for r in self.results if self.evaluate_classification(r))
        grounding_correct = sum(1 for r in self.results if self.evaluate_grounding(r))

        # Abstention accuracy: only calculate on designated unavailable-information cases
        abstention_cases = [r for r in self.results if r['expected'].get('expected_abstention', False)]
        abstention_correct = sum(1 for r in abstention_cases if self.evaluate_abstention(r))
        abstention_accuracy = abstention_correct / len(abstention_cases) if abstention_cases else 0

        # Incorrect abstention: abstaining on answerable queries
        answerable_cases = [r for r in self.results if not r['expected'].get('expected_abstention', False)]
        incorrect_abstention = sum(1 for r in answerable_cases
                                if r['actual'].get('grounding') in ['insufficient_context', 'unsupported'])

        durations = [r['actual']['duration_ms'] for r in self.results if 'duration_ms' in r['actual']]
        avg_duration = sum(durations) / len(durations) if durations else 0

        return {
            "total_cases": total,
            "successful": successful,
            "success_rate": successful / total if total > 0 else 0,
            "classification_accuracy": classification_correct / total if total > 0 else 0,
            "grounding_accuracy": grounding_correct / total if total > 0 else 0,
            "abstention_accuracy": abstention_accuracy,
            "abstention_cases_count": len(abstention_cases),
            "incorrect_abstention_count": incorrect_abstention,
            "answerable_cases_count": len(answerable_cases),
            "avg_duration_ms": avg_duration
        }

def main():
    runner = EvaluationRunner()

    # Load dataset
    cases = runner.load_dataset("evaluation/evaluation_dataset.json")
    print(f"Loaded {len(cases)} evaluation cases", flush=True)

    # Execute all cases for complete baseline
    print(f"Running all {len(cases)} evaluation cases", flush=True)

    for case in cases:
        result = runner.execute_case(case)
        runner.results.append(result)
        # Add small delay to respect API rate limits
        time.sleep(1)

    # Calculate metrics
    metrics = runner.calculate_metrics()

    # Save results
    output = {
        "evaluation_start": runner.start_time.isoformat(),
        "evaluation_end": datetime.now().isoformat(),
        "metrics": metrics,
        "results": runner.results
    }

    with open("evaluation/results/m4.2_full_evaluation_results.json", 'w') as f:
        json.dump(output, f, indent=2)

    print("\n=== Evaluation Results ===", flush=True)
    print(f"Total cases: {metrics['total_cases']}", flush=True)
    print(f"Successful: {metrics['successful']}", flush=True)
    print(f"Success rate: {metrics['success_rate']:.2%}", flush=True)
    print(f"Classification accuracy: {metrics['classification_accuracy']:.2%}", flush=True)
    print(f"Grounding accuracy: {metrics['grounding_accuracy']:.2%}", flush=True)
    print(f"Abstention accuracy (on {metrics['abstention_cases_count']} unanswerable cases): {metrics['abstention_accuracy']:.2%}", flush=True)
    print(f"Incorrect abstention (on {metrics['answerable_cases_count']} answerable cases): {metrics['incorrect_abstention_count']}", flush=True)
    print(f"Average duration: {metrics['avg_duration_ms']:.2f}ms", flush=True)
    print(f"\nResults saved to evaluation/results/m4.2_full_evaluation_results.json", flush=True)

if __name__ == "__main__":
    main()