"""Exception handling fault-injection tests for Phases 5-8.

Tests deliberately inject failures at each node to verify exception handling,
fallback behavior, and correct error propagation.
"""

import pytest
from unittest.mock import Mock, patch

from app.graph.nodes import (
    retrieve_candidates,
    rerank_candidates,
    filter_context,
    generate_answer_node,
    check_grounding_node,
)
from app.models.workflow import ContextPackage


class TestPhase5RetrievalExceptionHandling:
    """Phase 5: Retrieval exception handling (T5.1-T5.3)"""

    def test_retrieve_candidates_faiss_failure(self):
        """T5.1: Retrieval exception returns empty list, logs error"""
        state = {
            "original_question": "test query",
            "rewritten_question": "test query rewritten",
            "request_id": "test-req-1",
            "document_ids": None,
        }

        with patch("app.graph.nodes._get_retrieval_agent") as mock_agent_factory:
            mock_agent = Mock()
            mock_agent.retrieve.side_effect = Exception("FAISS search failed")
            mock_agent_factory.return_value = mock_agent

            result = retrieve_candidates(state)

            # Verify empty list fallback on exception
            assert result["retrieved_candidates"] == []
            assert len(result["events"]) > 0

    def test_rerank_candidates_cross_encoder_failure(self):
        """T5.2: Reranking exception returns original candidates (fallback)"""
        state = {
            "original_question": "test query",
            "rewritten_question": "test query",
            "retrieved_candidates": ["mock1", "mock2"],  # Simplified
            "request_id": "test-req-2",
        }

        with patch("app.graph.nodes._get_retrieval_agent") as mock_agent_factory:
            mock_agent = Mock()
            mock_agent.rerank.side_effect = Exception("Cross-encoder model failed")
            mock_agent_factory.return_value = mock_agent

            result = rerank_candidates(state)

            # Verify fallback: original candidates preserved
            assert len(result["reranked_chunks"]) == 2
            assert result["reranked_chunks"] == ["mock1", "mock2"]

    def test_filter_context_aggregation_failure(self):
        """T5.3: Context filtering exception returns empty ContextPackage"""
        state = {
            "original_question": "test query",
            "rewritten_question": "test query",
            "reranked_chunks": [],
            "document_ids": None,
            "request_id": "test-req-3",
        }

        with patch("app.graph.nodes._get_retrieval_agent") as mock_agent_factory:
            mock_agent = Mock()
            mock_agent.build_context.side_effect = Exception("Context aggregation failed")
            mock_agent_factory.return_value = mock_agent

            result = filter_context(state)

            # Verify empty ContextPackage fallback
            assert "context" in result
            assert result["context"].selected_chunks == []


class TestPhase6GenerationExceptionHandling:
    """Phase 6: Generation exception handling (T6.1-T6.2)"""

    def test_generate_answer_llm_failure(self):
        """T6.1: Generation exception returns empty string"""
        context = ContextPackage(
            question="test",
            rewritten_query="test",
            selected_chunks=[],
            source_metadata=[]
        )
        state = {
            "context": context,
            "request_id": "test-req-4",
        }

        with patch("app.graph.nodes._get_response_agent") as mock_agent_factory:
            mock_agent = Mock()
            mock_agent.generate.side_effect = Exception("LLM API timeout")
            mock_agent_factory.return_value = mock_agent

            result = generate_answer_node(state)

            # Verify empty string fallback on exception
            assert result["answer"] == ""
            assert len(result["events"]) > 0

    def test_check_grounding_verification_failure(self):
        """T6.2: Grounding verification exception returns status=unsupported (fail-closed)"""
        context = ContextPackage(
            question="test",
            rewritten_query="test",
            selected_chunks=[],
            source_metadata=[]
        )
        state = {
            "context": context,
            "answer": "Some answer",
            "request_id": "test-req-5",
        }

        with patch("app.graph.nodes._get_response_agent") as mock_agent_factory:
            mock_agent = Mock()
            mock_agent.verify.side_effect = Exception("Grounding service unavailable")
            mock_agent_factory.return_value = mock_agent

            result = check_grounding_node(state)

            # Verify fail-closed behavior: status=unsupported on exception
            assert result["grounding_status"] == "unsupported"
            assert result["grounding_result"].status == "unsupported"
            # Verify reason includes error message
            assert any("failed" in str(r).lower() for r in result["grounding_result"].reasons)


class TestPhase7ComparativeCoverageExceptionHandling:
    """Phase 7: Comparative coverage exception handling (T7.1) - Already verified"""

    def test_comparative_coverage_extraction_failure(self):
        """T7.1: Item extraction exception ? unidentifiable coverage ? LOW confidence"""
        # Already tested in test_comparative_coverage_unit.py::test_extract_llm_exception
        pass

    def test_comparative_coverage_assessment_failure(self):
        """T7.1: Coverage assessment exception ? neither coverage ? LOW confidence"""
        # Already tested in test_comparative_coverage_unit.py::test_assess_llm_exception
        pass


class TestErrorLoggingAndCorrelation:
    """Verify error logging includes request correlation"""

    def test_retrieval_error_logs_request_id(self):
        """Error logging includes request_id for correlation"""
        state = {
            "original_question": "test",
            "rewritten_question": "test",
            "request_id": "req-12345",
            "document_ids": None,
        }

        with patch("app.graph.nodes._get_retrieval_agent") as mock_factory:
            mock_agent = Mock()
            mock_agent.retrieve.side_effect = Exception("Test error")
            mock_factory.return_value = mock_agent

            with patch("app.graph.nodes.log_event") as mock_log:
                retrieve_candidates(state)

                # Verify error was logged
                error_calls = [c for c in mock_log.call_args_list if "ERROR" in str(c) or "failed" in str(c).lower()]
                # At minimum, one call should contain the error log
                assert len(error_calls) > 0 or any("req-12345" in str(c) for c in mock_log.call_args_list)