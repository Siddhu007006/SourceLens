"""Multi-turn evaluation for clarification and conversation memory."""
import json
import time
import requests
from typing import Dict, List
from datetime import datetime

API_BASE = "http://127.0.0.1:8000/api/v1"

class MultiTurnEvaluator:
    def __init__(self):
        self.results = []
        self.start_time = datetime.now()

    def submit_query(self, question: str, conversation_id: str = None) -> Dict:
        """Submit a query and return the response."""
        response = requests.post(
            f"{API_BASE}/query",
            json={
                "question": question,
                "conversation_id": conversation_id,
                "include_transparency": True
            },
            timeout=120
        )
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": response.text}

    def get_conversation(self, conversation_id: str) -> Dict:
        """Get conversation history."""
        response = requests.get(f"{API_BASE}/conversations/{conversation_id}")
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": response.text}

    def test_clarification(self):
        """Test clarification agent."""
        print("Testing Clarification Agent...", flush=True)

        # Test 1: Ambiguous query
        result = self.submit_query("What is the leave policy?")
        conv_id = result.get("conversation_id")

        self.results.append({
            "test_type": "clarification",
            "test_id": "C1",
            "query": "What is the leave policy?",
            "expected": "Should require clarification (which type of leave)",
            "actual": {
                "clarification_required": result.get("clarification_required"),
                "conversation_id": conv_id,
                "answer": result.get("answer")[:200] if result.get("answer") else None
            }
        })

        # Test 2: Clear query
        result = self.submit_query("How many days of sick leave are employees entitled to per year?")

        self.results.append({
            "test_type": "clarification",
            "test_id": "C2",
            "query": "How many days of sick leave are employees entitled to per year?",
            "expected": "Should not require clarification",
            "actual": {
                "clarification_required": result.get("clarification_required"),
                "answer": result.get("answer")[:200] if result.get("answer") else None
            }
        })

    def test_conversation_memory(self):
        """Test conversation memory agent."""
        print("Testing Conversation Memory Agent...", flush=True)

        # Test 1: HR domain contextual follow-up
        result1 = self.submit_query("How many days of sick leave are employees entitled to per year?")
        conv_id = result1.get("conversation_id")

        result2 = self.submit_query("What is the maximum accumulation?", conversation_id=conv_id)

        self.results.append({
            "test_type": "memory",
            "test_id": "M1",
            "domain": "HR",
            "initial_query": "How many days of sick leave are employees entitled to per year?",
            "follow_up": "What is the maximum accumulation?",
            "expected": "Should resolve 'maximum accumulation' to sick leave accumulation (30 days)",
            "actual": {
                "conversation_id": conv_id,
                "initial_answer": result1.get("answer")[:200] if result1.get("answer") else None,
                "follow_up_answer": result2.get("answer")[:200] if result2.get("answer") else None,
                "follow_up_citations": len(result2.get("citations", []))
            }
        })

        # Test 2: IT Support domain
        result1 = self.submit_query("What is the minimum password length?")
        conv_id = result1.get("conversation_id")

        result2 = self.submit_query("How often do they expire?", conversation_id=conv_id)

        self.results.append({
            "test_type": "memory",
            "test_id": "M2",
            "domain": "IT Support",
            "initial_query": "What is the minimum password length?",
            "follow_up": "How often do they expire?",
            "expected": "Should resolve 'they' to passwords (90 days)",
            "actual": {
                "conversation_id": conv_id,
                "initial_answer": result1.get("answer")[:200] if result1.get("answer") else None,
                "follow_up_answer": result2.get("answer")[:200] if result2.get("answer") else None,
                "follow_up_citations": len(result2.get("citations", []))
            }
        })

        # Test 3: Academic Administration domain
        result1 = self.submit_query("What is the minimum attendance requirement?")
        conv_id = result1.get("conversation_id")

        result2 = self.submit_query("What happens if I fall below it?", conversation_id=conv_id)

        self.results.append({
            "test_type": "memory",
            "test_id": "M3",
            "domain": "Academic Administration",
            "initial_query": "What is the minimum attendance requirement?",
            "follow_up": "What happens if I fall below it?",
            "expected": "Should resolve 'it' to minimum attendance (grade penalty or failure)",
            "actual": {
                "conversation_id": conv_id,
                "initial_answer": result1.get("answer")[:200] if result1.get("answer") else None,
                "follow_up_answer": result2.get("answer")[:200] if result2.get("answer") else None,
                "follow_up_citations": len(result2.get("citations", []))
            }
        })

    def test_conversation_restoration(self):
        """Test conversation restoration."""
        print("Testing Conversation Restoration...", flush=True)

        # Create a conversation
        result1 = self.submit_query("How many days of sick leave are employees entitled to per year?")
        conv_id = result1.get("conversation_id")

        # Add another turn
        self.submit_query("What is the maximum accumulation?", conversation_id=conv_id)

        # Restore conversation
        history = self.get_conversation(conv_id)

        self.results.append({
            "test_type": "restoration",
            "test_id": "R1",
            "conversation_id": conv_id,
            "expected": "Should return conversation with 2 turns",
            "actual": {
                "turns_count": len(history.get("turns", [])) if "turns" in history else 0,
                "error": history.get("error")
            }
        })

    def test_cross_domain_switching(self):
        """Test cross-domain context switching."""
        print("Testing Cross-Domain Switching...", flush=True)

        # Start with HR
        result1 = self.submit_query("How many days of sick leave are employees entitled to per year?")
        conv_id = result1.get("conversation_id")

        # Switch to IT Support
        result2 = self.submit_query("What is the minimum password length?", conversation_id=conv_id)

        self.results.append({
            "test_type": "cross_domain",
            "test_id": "X1",
            "conversation_id": conv_id,
            "domain_1": "HR",
            "domain_2": "IT Support",
            "expected": "Should handle domain switch correctly",
            "actual": {
                "answer_1_topic": "sick leave" if "sick leave" in result1.get("answer", "").lower() else "unknown",
                "answer_2_topic": "password" if "password" in result2.get("answer", "").lower() else "unknown",
                "answer_2_citations": len(result2.get("citations", []))
            }
        })

def main():
    print("Starting Multi-Turn Evaluation...", flush=True)

    # Start backend server if needed
    print("Ensure backend server is running at http://127.0.0.1:8000", flush=True)

    evaluator = MultiTurnEvaluator()

    # Run tests
    evaluator.test_clarification()
    time.sleep(2)

    evaluator.test_conversation_memory()
    time.sleep(2)

    evaluator.test_conversation_restoration()
    time.sleep(2)

    evaluator.test_cross_domain_switching()

    # Save results
    output = {
        "evaluation_start": evaluator.start_time.isoformat(),
        "evaluation_end": datetime.now().isoformat(),
        "total_tests": len(evaluator.results),
        "results": evaluator.results
    }

    with open("evaluation/results/m4.2_multiturn_results.json", 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\n=== Multi-Turn Evaluation Complete ===", flush=True)
    print(f"Total tests: {len(evaluator.results)}", flush=True)
    print(f"Results saved to evaluation/results/m4.2_multiturn_results.json", flush=True)

if __name__ == "__main__":
    main()