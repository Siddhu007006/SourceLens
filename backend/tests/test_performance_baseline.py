"""M4.2 Performance Baseline - Stage-Level Timing Measurements.

This module captures actual per-stage performance measurements across
all three knowledge domains (Academic, HR, IT Support) before M4.3 optimization.

Stages measured:
- Query understanding
- Conversation memory
- Query refinement
- Embedding generation
- Retrieval
- Ranking and filtering
- Clarification
- Response generation
- Conversation persistence
- Analytics recording
- Total execution
"""

import pytest
import time
from pathlib import Path


class TestPerformanceBaseline:
    """Capture pre-optimization performance baseline for M4.3 comparison."""

    @pytest.fixture
    def canonical_corpus_path(self):
        """Path to canonical PDF evaluation corpus."""
        return Path(__file__).parent.parent / "evaluation_documents"

    def test_stage_timing_instrumentation_exists(self):
        """Verify that stage_timing field is available in responses."""
        from app.models.responses import TransparencyPanel

        # Verify the data model supports stage_timing
        events = [
            {"stage": "validate_query", "latency_ms": 50},
            {"stage": "retrieve", "latency_ms": 200},
            {"stage": "generate", "latency_ms": 1000},
        ]

        # Build transparency panel to extract timing
        from app.generation.transparency_builder import _extract_stage_timing
        timing = _extract_stage_timing(events)

        assert timing is not None
        assert "validate_query" in timing
        assert timing["validate_query"] == 50
        assert "retrieve" in timing
        assert timing["retrieve"] == 200
        assert "generate" in timing
        assert timing["generate"] == 1000

    def test_stage_timing_extracts_all_known_stages(self):
        """Verify that all known workflow stages can be extracted."""
        known_stages = [
            "validate_query",
            "conversation_memory",
            "query_refinement",
            "embedding_generation",
            "retrieve",
            "rerank",
            "clarification",
            "generate",
            "conversation_persistence",
            "analytics_recording",
        ]

        events = [{"stage": stage, "latency_ms": 100 * i} for i, stage in enumerate(known_stages)]

        from app.generation.transparency_builder import _extract_stage_timing
        timing = _extract_stage_timing(events)

        assert len(timing) == len(known_stages)
        for stage in known_stages:
            assert stage in timing, f"Stage {stage} not found in timing extraction"

    def test_stage_timing_handles_missing_latencies(self):
        """Verify that missing latencies are handled gracefully."""
        events = [
            {"stage": "validate_query", "latency_ms": 50},
            {"stage": "retrieve"},  # Missing latency_ms
            {"stage": "generate", "latency_ms": 1000},
        ]

        from app.generation.transparency_builder import _extract_stage_timing
        timing = _extract_stage_timing(events)

        # Should only include stages with valid latencies
        assert "validate_query" in timing
        assert "retrieve" not in timing
        assert "generate" in timing

    def test_stage_timing_handles_empty_events(self):
        """Verify that empty events list returns empty timing dict."""
        from app.generation.transparency_builder import _extract_stage_timing
        timing = _extract_stage_timing([])

        assert timing == {}

    def test_stage_timing_handles_none_events(self):
        """Verify that None events returns empty timing dict."""
        from app.generation.transparency_builder import _extract_stage_timing
        timing = _extract_stage_timing(None)

        assert timing == {}

    def test_performance_baseline_recording(self, canonical_corpus_path):
        """Record actual performance baseline with representative queries.

        This test executes a small set of representative queries across
        the three knowledge domains and records the stage timing results.

        The results are printed to stdout for manual recording in the
        M4.2 baseline report.

        Note: This test requires the evaluation corpus to be ingested and
        the backend to be running with a valid API key.
        """
        import httpx

        # Representative queries for each domain
        test_queries = [
            {
                "domain": "Academic",
                "query": "What is the attendance policy?",
                "description": "Simple factual query in Academic domain",
            },
            {
                "domain": "HR",
                "query": "How many sick leave days are available?",
                "description": "Policy detail query in HR domain",
            },
            {
                "domain": "IT Support",
                "query": "How do I connect to VPN?",
                "description": "Procedural query in IT Support domain",
            },
        ]

        print("\n" + "=" * 80)
        print("M4.2 PERFORMANCE BASELINE MEASUREMENT")
        print("=" * 80)

        for test_case in test_queries:
            print(f"\nDomain: {test_case['domain']}")
            print(f"Query: {test_case['query']}")
            print(f"Description: {test_case['description']}")

            # Submit query via API
            try:
                response = httpx.post(
                    "http://127.0.0.1:8000/api/v1/query",
                    json={
                        "question": test_case["query"],
                        "document_ids": [],  # Use all documents
                        "conversation_id": None,
                    },
                    timeout=120.0,
                )

                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer", {})
                    transparency = answer.get("transparency", {})
                    stage_timing = transparency.get("stage_timing", {})

                    print("\nStage Timing Results:")
                    if stage_timing:
                        for stage, latency in sorted(stage_timing.items()):
                            print(f"  {stage:30s}: {latency:8.2f} ms")

                        total = sum(stage_timing.values())
                        print(f"  {'TOTAL':30s}: {total:8.2f} ms")
                    else:
                        print("  No stage timing data available")
                        print("  (This is expected if timing instrumentation is not yet complete)")
                else:
                    print(f"Error: API returned status {response.status_code}")
                    print(f"Response: {response.text[:200]}")

            except Exception as e:
                print(f"Error executing query: {e}")
                print("(This is expected if backend is not running or API key is not configured)")

        print("\n" + "=" * 80)
        print("NOTE: Actual timing values depend on:")
        print("  - Backend server load")
        print("  - Provider API response times")
        print("  - Network latency")
        print("  - Embedding model warm-up state")
        print("=" * 80 + "\n")

        # This test always passes - it's for data collection, not validation
        assert True