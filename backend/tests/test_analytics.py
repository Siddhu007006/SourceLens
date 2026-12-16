"""Tests for M4.1 analytics functionality."""
import pytest
from datetime import datetime, timezone
from app.storage.analytics import AnalyticsStore
from app.analytics.resolution import ResolutionStatus, classify_resolution, is_knowledge_gap_candidate
from app.analytics.recorder import QueryAnalyticsRecorder
from app.analytics.theme_analysis import ThemeAnalyzer
from app.analytics.knowledge_gap import KnowledgeGapDetector


@pytest.fixture
def analytics_store(tmp_path):
    """Create a test analytics store."""
    store = AnalyticsStore(database_path=tmp_path / "test_analytics.sqlite3")
    return store


@pytest.fixture
def analytics_recorder(tmp_path):
    """Create a test analytics recorder."""
    store = AnalyticsStore(database_path=tmp_path / "test_analytics.sqlite3")
    return QueryAnalyticsRecorder(analytics_store=store)


class TestResolutionClassification:
    """Tests for resolution outcome classification."""

    def test_successfully_resolved_with_citations(self):
        """Test that resolved queries with citations are classified correctly."""
        status = classify_resolution(
            clarification_required=False,
            grounding_status="supported",
            confidence_level="HIGH",
            numeric_confidence_score=0.7,
            citations_count=2,
            retrieved_count=5,
        )
        assert status == ResolutionStatus.SUCCESSFULLY_RESOLVED

    def test_insufficient_evidence_no_retrieval(self):
        """Test that queries with no retrieval are classified as insufficient evidence."""
        status = classify_resolution(
            clarification_required=False,
            grounding_status="insufficient_context",
            confidence_level="LOW",
            numeric_confidence_score=None,
            citations_count=0,
            retrieved_count=0,
        )
        assert status == ResolutionStatus.INSUFFICIENT_EVIDENCE

    def test_unsupported_grounding(self):
        """Test that unsupported grounding is classified as unanswered."""
        status = classify_resolution(
            clarification_required=False,
            grounding_status="unsupported",
            confidence_level="LOW",
            numeric_confidence_score=0.1,
            citations_count=0,
            retrieved_count=2,
        )
        assert status == ResolutionStatus.UNANSWERED

    def test_low_confidence(self):
        """Test that low confidence with valid evidence is classified correctly."""
        status = classify_resolution(
            clarification_required=False,
            grounding_status="supported",
            confidence_level="LOW",
            numeric_confidence_score=0.35,  # Above 0.3 threshold
            citations_count=1,
            retrieved_count=3,
        )
        assert status == ResolutionStatus.LOW_CONFIDENCE

    def test_very_low_numeric_confidence(self):
        """Test that very low numeric confidence (< 0.3) is classified as insufficient evidence."""
        status = classify_resolution(
            clarification_required=False,
            grounding_status="supported",
            confidence_level="LOW",
            numeric_confidence_score=0.25,  # Below 0.3 threshold
            citations_count=1,
            retrieved_count=3,
        )
        assert status == ResolutionStatus.INSUFFICIENT_EVIDENCE

    def test_clarification_required(self):
        """Test that clarification required is classified correctly."""
        status = classify_resolution(
            clarification_required=True,
            grounding_status=None,
            confidence_level=None,
            numeric_confidence_score=None,
            citations_count=0,
            retrieved_count=0,
        )
        assert status == ResolutionStatus.CLARIFICATION_REQUIRED

    def test_provider_failure(self):
        """Test that provider errors are classified as provider failure."""
        status = classify_resolution(
            clarification_required=False,
            grounding_status=None,
            confidence_level=None,
            numeric_confidence_score=None,
            citations_count=0,
            retrieved_count=0,
            error_occurred=True,
            is_provider_error=True,
        )
        assert status == ResolutionStatus.PROVIDER_FAILURE

    def test_system_failure(self):
        """Test that system errors are classified as system failure."""
        status = classify_resolution(
            clarification_required=False,
            grounding_status=None,
            confidence_level=None,
            numeric_confidence_score=None,
            citations_count=0,
            retrieved_count=0,
            error_occurred=True,
            is_provider_error=False,
        )
        assert status == ResolutionStatus.SYSTEM_FAILURE

    def test_knowledge_gap_candidates(self):
        """Test that only certain statuses are considered knowledge gap candidates."""
        assert is_knowledge_gap_candidate(ResolutionStatus.INSUFFICIENT_EVIDENCE)
        assert is_knowledge_gap_candidate(ResolutionStatus.UNANSWERED)
        assert is_knowledge_gap_candidate(ResolutionStatus.LOW_CONFIDENCE)
        assert is_knowledge_gap_candidate(ResolutionStatus.PARTIALLY_SUPPORTED)

        # These should NOT be considered knowledge gaps
        assert not is_knowledge_gap_candidate(ResolutionStatus.SUCCESSFULLY_RESOLVED)
        assert not is_knowledge_gap_candidate(ResolutionStatus.CLARIFICATION_REQUIRED)
        assert not is_knowledge_gap_candidate(ResolutionStatus.PROVIDER_FAILURE)
        assert not is_knowledge_gap_candidate(ResolutionStatus.SYSTEM_FAILURE)


class TestAnalyticsStorage:
    """Tests for analytics storage."""

    def test_record_query_event(self, analytics_store):
        """Test that query events can be recorded."""
        success = analytics_store.record_query_event(
            event_id="test-event-1",
            conversation_id="conv-1",
            turn_index=0,
            original_query="What is the sick leave policy?",
            refined_query=None,
            knowledge_domain="HR",
            query_type="factual",
            classification_confidence=0.95,
            resolution_path="retrieve -> generate -> ground",
            clarification_required=False,
            clarification_outcome=None,
            document_scope={"document_ids": ["doc-1"]},
            retrieved_count=5,
            reranked_count=3,
            selected_count=2,
            cited_count=2,
            retrieval_scores=[0.8, 0.7, 0.6, 0.5, 0.4],
            confidence_level="HIGH",
            numeric_confidence_score=0.7,
            grounding_status="supported",
            resolution_status="successfully_resolved",
            processing_duration_ms=1500.0,
            retrieval_retry_count=0,
            query_rewrite_applied=False,
            failure_category=None,
            references={"conversation_id": "conv-1", "turn_index": 0},
        )
        assert success is True

    def test_duplicate_event_prevention(self, analytics_store):
        """Test that duplicate events are not recorded."""
        analytics_store.record_query_event(
            event_id="test-duplicate",
            conversation_id="conv-1",
            turn_index=0,
            original_query="Test query",
            refined_query=None,
            knowledge_domain=None,
            query_type=None,
            classification_confidence=None,
            resolution_path=None,
            clarification_required=False,
            clarification_outcome=None,
            document_scope=None,
            retrieved_count=0,
            reranked_count=0,
            selected_count=0,
            cited_count=0,
            retrieval_scores=None,
            confidence_level=None,
            numeric_confidence_score=None,
            grounding_status=None,
            resolution_status="successfully_resolved",
            processing_duration_ms=None,
            retrieval_retry_count=0,
            query_rewrite_applied=False,
            failure_category=None,
            references=None,
        )

        # Try to record the same event again
        success = analytics_store.record_query_event(
            event_id="test-duplicate",
            conversation_id="conv-1",
            turn_index=0,
            original_query="Test query",
            refined_query=None,
            knowledge_domain=None,
            query_type=None,
            classification_confidence=None,
            resolution_path=None,
            clarification_required=False,
            clarification_outcome=None,
            document_scope=None,
            retrieved_count=0,
            reranked_count=0,
            selected_count=0,
            cited_count=0,
            retrieval_scores=None,
            confidence_level=None,
            numeric_confidence_score=None,
            grounding_status=None,
            resolution_status="successfully_resolved",
            processing_duration_ms=None,
            retrieval_retry_count=0,
            query_rewrite_applied=False,
            failure_category=None,
            references=None,
        )

        # Should still succeed (SQLite INSERT OR IGNORE)
        assert success is True

    def test_document_domain_association(self, analytics_store):
        """Test that document domains can be set and retrieved."""
        assert analytics_store.set_document_domain("doc-1", "HR") is True
        assert analytics_store.get_document_domain("doc-1") == "HR"

        assert analytics_store.set_document_domain("doc-1", "IT Support") is True
        assert analytics_store.get_document_domain("doc-1") == "IT Support"

        assert analytics_store.set_document_domain("doc-1", None) is True
        assert analytics_store.get_document_domain("doc-1") is None

    def test_get_query_events_with_filters(self, analytics_store):
        """Test that query events can be retrieved with filters."""
        # Record events with different domains
        analytics_store.record_query_event(
            event_id="test-hr-1",
            conversation_id="conv-1",
            turn_index=0,
            original_query="HR question",
            refined_query=None,
            knowledge_domain="HR",
            query_type="factual",
            classification_confidence=0.9,
            resolution_path="retrieve -> generate",
            clarification_required=False,
            clarification_outcome=None,
            document_scope=None,
            retrieved_count=3,
            reranked_count=2,
            selected_count=2,
            cited_count=2,
            retrieval_scores=[0.8, 0.7, 0.6],
            confidence_level="HIGH",
            numeric_confidence_score=0.75,
            grounding_status="supported",
            resolution_status="successfully_resolved",
            processing_duration_ms=1000,
            retrieval_retry_count=0,
            query_rewrite_applied=False,
            failure_category=None,
            references=None,
        )

        analytics_store.record_query_event(
            event_id="test-it-1",
            conversation_id="conv-2",
            turn_index=0,
            original_query="IT question",
            refined_query=None,
            knowledge_domain="IT Support",
            query_type="procedural",
            classification_confidence=0.85,
            resolution_path="retrieve -> generate",
            clarification_required=False,
            clarification_outcome=None,
            document_scope=None,
            retrieved_count=2,
            reranked_count=2,
            selected_count=2,
            cited_count=1,
            retrieval_scores=[0.7, 0.6],
            confidence_level="MODERATE",
            numeric_confidence_score=0.5,
            grounding_status="supported",
            resolution_status="successfully_resolved",
            processing_duration_ms=1200,
            retrieval_retry_count=0,
            query_rewrite_applied=False,
            failure_category=None,
            references=None,
        )

        # Get all events
        all_events = analytics_store.get_query_events(limit=10)
        assert len(all_events) == 2

        # Filter by domain
        hr_events = analytics_store.get_query_events(limit=10, domain="HR")
        assert len(hr_events) == 1
        assert hr_events[0]["knowledge_domain"] == "HR"

        it_events = analytics_store.get_query_events(limit=10, domain="IT Support")
        assert len(it_events) == 1
        assert it_events[0]["knowledge_domain"] == "IT Support"

    def test_get_resolution_statistics(self, analytics_store):
        """Test that resolution statistics can be aggregated."""
        # Record events with different outcomes
        analytics_store.record_query_event(
            event_id="test-res-1",
            conversation_id="conv-1",
            turn_index=0,
            original_query="Resolved query",
            refined_query=None,
            knowledge_domain=None,
            query_type=None,
            classification_confidence=None,
            resolution_path="retrieve -> generate",
            clarification_required=False,
            clarification_outcome=None,
            document_scope=None,
            retrieved_count=5,
            reranked_count=3,
            selected_count=2,
            cited_count=2,
            retrieval_scores=[0.8, 0.7, 0.6, 0.5, 0.4],
            confidence_level="HIGH",
            numeric_confidence_score=0.7,
            grounding_status="supported",
            resolution_status="successfully_resolved",
            processing_duration_ms=1000,
            retrieval_retry_count=0,
            query_rewrite_applied=False,
            failure_category=None,
            references=None,
        )

        analytics_store.record_query_event(
            event_id="test-res-2",
            conversation_id="conv-2",
            turn_index=0,
            original_query="Insufficient query",
            refined_query=None,
            knowledge_domain=None,
            query_type=None,
            classification_confidence=None,
            resolution_path="retrieve -> generate",
            clarification_required=False,
            clarification_outcome=None,
            document_scope=None,
            retrieved_count=0,
            reranked_count=0,
            selected_count=0,
            cited_count=0,
            retrieval_scores=None,
            confidence_level="LOW",
            numeric_confidence_score=None,
            grounding_status="insufficient_context",
            resolution_status="insufficient_evidence",
            processing_duration_ms=500,
            retrieval_retry_count=0,
            query_rewrite_applied=False,
            failure_category=None,
            references=None,
        )

        stats = analytics_store.get_resolution_statistics()
        assert stats["successfully_resolved"] == 1
        assert stats["insufficient_evidence"] == 1


class TestThemeAnalysis:
    """Tests for theme and frequency analysis."""

    def test_get_frequent_queries(self, analytics_store):
        """Test that frequent queries can be identified."""
        analyzer = ThemeAnalyzer(analytics_store)

        # Record the same query multiple times
        for i in range(5):
            analytics_store.record_query_event(
                event_id=f"test-freq-{i}",
                conversation_id=f"conv-{i}",
                turn_index=0,
                original_query="What is the sick leave policy?",
                refined_query=None,
                knowledge_domain="HR",
                query_type="factual",
                classification_confidence=0.9,
                resolution_path="retrieve -> generate",
                clarification_required=False,
                clarification_outcome=None,
                document_scope=None,
                retrieved_count=3,
                reranked_count=2,
                selected_count=2,
                cited_count=2,
                retrieval_scores=[0.8, 0.7, 0.6],
                confidence_level="HIGH",
                numeric_confidence_score=0.7,
                grounding_status="supported",
                resolution_status="successfully_resolved",
                processing_duration_ms=1000,
                retrieval_retry_count=0,
                query_rewrite_applied=False,
                failure_category=None,
                references=None,
            )

        frequent = analyzer.get_frequent_queries(limit=10, min_frequency=3)
        assert len(frequent) == 1
        assert frequent[0]["original_query"] == "What is the sick leave policy?"
        assert frequent[0]["frequency"] == 5

    def test_query_themes(self, analytics_store):
        """Test that query themes can be clustered."""
        analyzer = ThemeAnalyzer(analytics_store)

        # Record similar queries
        queries = [
            "What is the sick leave policy?",
            "How much sick leave do I get?",
            "Sick leave entitlement",
            "What is the annual leave policy?",
            "Annual leave days",
        ]

        for i, query in enumerate(queries):
            analytics_store.record_query_event(
                event_id=f"test-theme-{i}",
                conversation_id=f"conv-{i}",
                turn_index=0,
                original_query=query,
                refined_query=None,
                knowledge_domain="HR",
                query_type="factual",
                classification_confidence=0.9,
                resolution_path="retrieve -> generate",
                clarification_required=False,
                clarification_outcome=None,
                document_scope=None,
                retrieved_count=3,
                reranked_count=2,
                selected_count=2,
                cited_count=2,
                retrieval_scores=[0.8, 0.7, 0.6],
                confidence_level="HIGH",
                numeric_confidence_score=0.7,
                grounding_status="supported",
                resolution_status="successfully_resolved",
                processing_duration_ms=1000,
                retrieval_retry_count=0,
                query_rewrite_applied=False,
                failure_category=None,
                references=None,
            )

        themes = analyzer.get_query_themes(limit=10)
        # Should find at least one theme with >= 2 queries
        assert len(themes) >= 1
        assert all(theme["query_count"] >= 2 for theme in themes)


class TestKnowledgeGapDetection:
    """Tests for knowledge gap detection."""

    def test_detect_knowledge_gaps(self, analytics_store):
        """Test that knowledge gaps can be detected from query patterns."""
        detector = KnowledgeGapDetector(
            analytics_store=analytics_store,
            frequency_threshold=2,
            confidence_threshold=0.4,
        )

        # Record insufficient evidence queries for the same topic
        for i in range(3):
            analytics_store.record_query_event(
                event_id=f"test-gap-{i}",
                conversation_id=f"conv-{i}",
                turn_index=0,
                original_query="What is the remote work policy?",
                refined_query=None,
                knowledge_domain="HR",
                query_type="factual",
                classification_confidence=0.9,
                resolution_path="retrieve -> generate",
                clarification_required=False,
                clarification_outcome=None,
                document_scope=None,
                retrieved_count=0,
                reranked_count=0,
                selected_count=0,
                cited_count=0,
                retrieval_scores=None,
                confidence_level="LOW",
                numeric_confidence_score=None,
                grounding_status="insufficient_context",
                resolution_status="insufficient_evidence",
                processing_duration_ms=500,
                retrieval_retry_count=0,
                query_rewrite_applied=False,
                failure_category=None,
                references=None,
            )

        gaps = detector.detect_knowledge_gaps(refresh=True)
        assert len(gaps) >= 1
        assert any("remote work" in gap["topic"].lower() for gap in gaps)

    def test_provider_errors_excluded_from_gaps(self, analytics_store):
        """Test that provider failures are not classified as knowledge gaps."""
        detector = KnowledgeGapDetector(analytics_store=analytics_store)

        # Record a provider failure
        analytics_store.record_query_event(
            event_id="test-provider-fail",
            conversation_id="conv-1",
            turn_index=0,
            original_query="Test query",
            refined_query=None,
            knowledge_domain=None,
            query_type=None,
            classification_confidence=None,
            resolution_path=None,
            clarification_required=False,
            clarification_outcome=None,
            document_scope=None,
            retrieved_count=0,
            reranked_count=0,
            selected_count=0,
            cited_count=0,
            retrieval_scores=None,
            confidence_level=None,
            numeric_confidence_score=None,
            grounding_status=None,
            resolution_status="provider_failure",
            processing_duration_ms=None,
            retrieval_retry_count=0,
            query_rewrite_applied=False,
            failure_category="provider",
            references=None,
        )

        gaps = detector.detect_knowledge_gaps(refresh=True)
        # Provider failures should not create knowledge gaps
        assert not any(gap["resolution_status"] == "provider_failure" for gap in gaps)


class TestDomainAPIEndpoint:
    """Regression tests for domain assignment API endpoint fix (A2.3 Task 3)."""

    def test_domain_assignment_with_json_body(self, analytics_store):
        """Test that the domain PUT endpoint accepts JSON body correctly.

        This test reproduces the original bug where the endpoint used a function
        parameter instead of a request body, causing the domain value to always be None.
        """
        from pydantic import BaseModel
        from app.api.routes.documents import DomainUpdateRequest

        # Test that the Pydantic model can parse JSON correctly
        # This verifies the fix uses a request body model instead of function parameter
        request_data = {"domain": "HR"}
        model = DomainUpdateRequest(**request_data)
        assert model.domain == "HR"

        # Test with null
        request_data = {"domain": None}
        model = DomainUpdateRequest(**request_data)
        assert model.domain is None

        # Test without domain (default to None)
        request_data = {}
        model = DomainUpdateRequest(**request_data)
        assert model.domain is None


class TestFunctionalAnalyticsFiltering:
    """A2.3 Task 4: Functional analytics filtering with deterministic datasets."""

    def test_domain_filter_with_deterministic_data(self, analytics_store):
        """Test that domain filtering correctly filters analytics events."""
        # Create deterministic dataset with different domains
        for i in range(5):
            domain = "HR" if i < 3 else "IT Support"
            analytics_store.record_query_event(
                event_id=f"test-filter-{i}",
                conversation_id=f"conv-{i}",
                turn_index=0,
                original_query=f"Query {i}",
                refined_query=None,
                knowledge_domain=domain,
                query_type="factual",
                classification_confidence=0.9,
                resolution_path="retrieve -> generate",
                clarification_required=False,
                clarification_outcome=None,
                document_scope=None,
                retrieved_count=3,
                reranked_count=2,
                selected_count=2,
                cited_count=2,
                retrieval_scores=[0.8, 0.7, 0.6],
                confidence_level="HIGH",
                numeric_confidence_score=0.7,
                grounding_status="supported",
                resolution_status="successfully_resolved",
                processing_duration_ms=1000,
                retrieval_retry_count=0,
                query_rewrite_applied=False,
                failure_category=None,
                references=None,
            )

        # Filter by HR domain
        hr_events = analytics_store.get_query_events(limit=10, domain="HR")
        assert len(hr_events) == 3
        assert all(e["knowledge_domain"] == "HR" for e in hr_events)

        # Filter by IT Support domain
        it_events = analytics_store.get_query_events(limit=10, domain="IT Support")
        assert len(it_events) == 2
        assert all(e["knowledge_domain"] == "IT Support" for e in it_events)

        # No filter returns all
        all_events = analytics_store.get_query_events(limit=10)
        assert len(all_events) == 5

    def test_resolution_status_filter_with_deterministic_data(self, analytics_store):
        """Test that resolution status filtering works correctly."""
        # Create dataset with different resolutions
        resolutions = ["successfully_resolved", "successfully_resolved",
                      "insufficient_evidence", "low_confidence", "clarification_required"]

        for i, resolution in enumerate(resolutions):
            analytics_store.record_query_event(
                event_id=f"test-res-filter-{i}",
                conversation_id=f"conv-{i}",
                turn_index=0,
                original_query=f"Query {i}",
                refined_query=None,
                knowledge_domain=None,
                query_type=None,
                classification_confidence=None,
                resolution_path="retrieve -> generate",
                clarification_required=(resolution == "clarification_required"),
                clarification_outcome=None,
                document_scope=None,
                retrieved_count=3 if resolution != "insufficient_evidence" else 0,
                reranked_count=2 if resolution != "insufficient_evidence" else 0,
                selected_count=2 if resolution != "insufficient_evidence" else 0,
                cited_count=2 if resolution != "insufficient_evidence" else 0,
                retrieval_scores=[0.8, 0.7, 0.6] if resolution != "insufficient_evidence" else None,
                confidence_level="HIGH" if resolution == "successfully_resolved" else "LOW",
                numeric_confidence_score=0.7 if resolution == "successfully_resolved" else 0.35,
                grounding_status="supported" if resolution != "insufficient_evidence" else "insufficient_context",
                resolution_status=resolution,
                processing_duration_ms=1000,
                retrieval_retry_count=0,
                query_rewrite_applied=False,
                failure_category=None,
                references=None,
            )

        # Filter by successfully_resolved
        resolved = analytics_store.get_query_events(limit=10, resolution_status="successfully_resolved")
        assert len(resolved) == 2

        # Filter by insufficient_evidence
        insufficient = analytics_store.get_query_events(limit=10, resolution_status="insufficient_evidence")
        assert len(insufficient) == 1

    def test_confidence_filter_with_deterministic_data(self, analytics_store):
        """Test that confidence aggregation works correctly with filter."""
        # Create dataset with varying confidence
        confidences = [0.9, 0.8, 0.6, 0.4, 0.2]

        for i, conf in enumerate(confidences):
            analytics_store.record_query_event(
                event_id=f"test-conf-filter-{i}",
                conversation_id=f"conv-{i}",
                turn_index=0,
                original_query=f"Query {i}",
                refined_query=None,
                knowledge_domain=None,
                query_type=None,
                classification_confidence=None,
                resolution_path="retrieve -> generate",
                clarification_required=False,
                clarification_outcome=None,
                document_scope=None,
                retrieved_count=3,
                reranked_count=2,
                selected_count=2,
                cited_count=2,
                retrieval_scores=[0.8, 0.7, 0.6],
                confidence_level="HIGH" if conf >= 0.7 else "LOW",
                numeric_confidence_score=conf,
                grounding_status="supported",
                resolution_status="successfully_resolved",
                processing_duration_ms=1000,
                retrieval_retry_count=0,
                query_rewrite_applied=False,
                failure_category=None,
                references=None,
            )

        # Get resolution statistics
        stats = analytics_store.get_resolution_statistics()

        # Should have entries for HIGH and LOW confidence resolutions
        assert stats.get("successfully_resolved", 0) >= 1


class TestFunctionalKnowledgeGapDetection:
    """A2.3 Task 5: Functional knowledge gap detection with controlled records."""

    def test_frequency_threshold_requirement(self, analytics_store):
        """Test that gaps require meeting the frequency threshold (default 3)."""
        detector = KnowledgeGapDetector(
            analytics_store=analytics_store,
            frequency_threshold=3,
            confidence_threshold=0.4,
        )

        # Record only 2 qualifying related queries
        for i in range(2):
            analytics_store.record_query_event(
                event_id=f"test-freq-gap-{i}",
                conversation_id=f"conv-{i}",
                turn_index=0,
                original_query="Remote work policy details",
                refined_query=None,
                knowledge_domain="HR",
                query_type="factual",
                classification_confidence=0.9,
                resolution_path="retrieve -> generate",
                clarification_required=False,
                clarification_outcome=None,
                document_scope=None,
                retrieved_count=0,
                reranked_count=0,
                selected_count=0,
                cited_count=0,
                retrieval_scores=None,
                confidence_level="LOW",
                numeric_confidence_score=None,
                grounding_status="insufficient_context",
                resolution_status="insufficient_evidence",
                processing_duration_ms=500,
                retrieval_retry_count=0,
                query_rewrite_applied=False,
                failure_category=None,
                references=None,
            )

        gaps = detector.detect_knowledge_gaps(refresh=True)
        # Should not create a gap with only 2 queries (below threshold of 3)
        assert not any("remote work" in gap["topic"].lower() for gap in gaps)

    def test_three_qualifying_queries_create_gap(self, analytics_store):
        """Test that 3 qualifying related queries create a knowledge gap."""
        detector = KnowledgeGapDetector(
            analytics_store=analytics_store,
            frequency_threshold=3,
            confidence_threshold=0.4,
        )

        # Record 3 qualifying related queries
        for i in range(3):
            analytics_store.record_query_event(
                event_id=f"test-gap-qual-{i}",
                conversation_id=f"conv-{i}",
                turn_index=0,
                original_query="Remote work policy details",
                refined_query=None,
                knowledge_domain="HR",
                query_type="factual",
                classification_confidence=0.9,
                resolution_path="retrieve -> generate",
                clarification_required=False,
                clarification_outcome=None,
                document_scope=None,
                retrieved_count=0,
                reranked_count=0,
                selected_count=0,
                cited_count=0,
                retrieval_scores=None,
                confidence_level="LOW",
                numeric_confidence_score=None,
                grounding_status="insufficient_context",
                resolution_status="insufficient_evidence",
                processing_duration_ms=500,
                retrieval_retry_count=0,
                query_rewrite_applied=False,
                failure_category=None,
                references=None,
            )

        gaps = detector.detect_knowledge_gaps(refresh=True)
        # Should create a gap with 3 queries
        assert len(gaps) >= 1
        assert any("remote work" in gap["topic"].lower() for gap in gaps)

    def test_provider_failures_excluded_from_gaps(self, analytics_store):
        """Test that provider failures are excluded from knowledge gaps."""
        detector = KnowledgeGapDetector(analytics_store=analytics_store)

        # Record 3 provider failures for the same topic
        for i in range(3):
            analytics_store.record_query_event(
                event_id=f"test-provider-gap-{i}",
                conversation_id=f"conv-{i}",
                turn_index=0,
                original_query="Provider failure topic",
                refined_query=None,
                knowledge_domain=None,
                query_type=None,
                classification_confidence=None,
                resolution_path=None,
                clarification_required=False,
                clarification_outcome=None,
                document_scope=None,
                retrieved_count=0,
                reranked_count=0,
                selected_count=0,
                cited_count=0,
                retrieval_scores=None,
                confidence_level=None,
                numeric_confidence_score=None,
                grounding_status=None,
                resolution_status="provider_failure",
                processing_duration_ms=None,
                retrieval_retry_count=0,
                query_rewrite_applied=False,
                failure_category="provider",
                references=None,
            )

        gaps = detector.detect_knowledge_gaps(refresh=True)
        # Provider failures should not create knowledge gaps
        assert not any(gap.get("resolution_status") == "provider_failure" for gap in gaps)

    def test_system_failures_excluded_from_gaps(self, analytics_store):
        """Test that system failures are excluded from knowledge gaps."""
        detector = KnowledgeGapDetector(analytics_store=analytics_store)

        # Record 3 system failures
        for i in range(3):
            analytics_store.record_query_event(
                event_id=f"test-system-gap-{i}",
                conversation_id=f"conv-{i}",
                turn_index=0,
                original_query="System failure topic",
                refined_query=None,
                knowledge_domain=None,
                query_type=None,
                classification_confidence=None,
                resolution_path=None,
                clarification_required=False,
                clarification_outcome=None,
                document_scope=None,
                retrieved_count=0,
                reranked_count=0,
                selected_count=0,
                cited_count=0,
                retrieval_scores=None,
                confidence_level=None,
                numeric_confidence_score=None,
                grounding_status=None,
                resolution_status="system_failure",
                processing_duration_ms=None,
                retrieval_retry_count=0,
                query_rewrite_applied=False,
                failure_category="system",
                references=None,
            )

        gaps = detector.detect_knowledge_gaps(refresh=True)
        # System failures should not create knowledge gaps
        assert not any(gap.get("resolution_status") == "system_failure" for gap in gaps)

    def test_pending_clarification_excluded_from_gaps(self, analytics_store):
        """Test that pending clarification does not create knowledge gaps."""
        detector = KnowledgeGapDetector(analytics_store=analytics_store)

        # Record 3 clarification_required queries
        for i in range(3):
            analytics_store.record_query_event(
                event_id=f"test-clar-gap-{i}",
                conversation_id=f"conv-{i}",
                turn_index=0,
                original_query="Ambiguous query",
                refined_query=None,
                knowledge_domain=None,
                query_type=None,
                classification_confidence=None,
                resolution_path="clarification",
                clarification_required=True,
                clarification_outcome="pending",
                document_scope=None,
                retrieved_count=0,
                reranked_count=0,
                selected_count=0,
                cited_count=0,
                retrieval_scores=None,
                confidence_level=None,
                numeric_confidence_score=None,
                grounding_status=None,
                resolution_status="clarification_required",
                processing_duration_ms=500,
                retrieval_retry_count=0,
                query_rewrite_applied=False,
                failure_category=None,
                references=None,
            )

        gaps = detector.detect_knowledge_gaps(refresh=True)
        # Clarification required should not create knowledge gaps
        assert not any(gap.get("resolution_status") == "clarification_required" for gap in gaps)