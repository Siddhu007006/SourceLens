"""Integration tests for M2.3 Response Generation Agent.

Tests end-to-end workflows with confidence calculation, citation extraction,
and query-type-specific formatting.
"""

import pytest

from app.generation.confidence import calculate_confidence
from app.generation.citation_validator import extract_citations
from app.generation.generator import _get_system_instruction
from app.models.workflow import ChunkModel, ContextPackage, GroundingResult, RerankedChunk


def _make_chunk(
    chunk_id: str,
    text: str,
    score: float = 0.75,
) -> RerankedChunk:
    """Helper to create a test chunk."""
    chunk = ChunkModel(
        chunk_id=chunk_id,
        document_id="doc1",
        filename="test.pdf",
        file_type="pdf",
        page_number=1,
        section="Section 1",
        text=text,
    )
    return RerankedChunk(chunk=chunk, score=score, rerank_score=score)


class TestSystemInstructionByQueryType:
    """Test that system instructions are properly selected by query type."""

    def test_factual_instruction_retrieved(self):
        """Factual query type should retrieve factual-specific instruction."""
        instruction = _get_system_instruction("factual")
        assert "fact" in instruction.lower()
        assert "concise" in instruction.lower() or "specific" in instruction.lower()

    def test_procedural_instruction_retrieved(self):
        """Procedural query type should retrieve procedural-specific instruction."""
        instruction = _get_system_instruction("procedural")
        assert "step" in instruction.lower() or "instruction" in instruction.lower()
        assert "numbered" in instruction.lower() or "sequence" in instruction.lower()

    def test_comparative_instruction_retrieved(self):
        """Comparative query type should retrieve comparative-specific instruction."""
        instruction = _get_system_instruction("comparative")
        assert "compar" in instruction.lower() or "simil" in instruction.lower()
        assert "differ" in instruction.lower()

    def test_default_instruction_for_none(self):
        """None query type should return default instruction."""
        instruction = _get_system_instruction(None)
        assert "grounded" in instruction.lower()
        assert "ORIGINAL" in instruction or "original" in instruction.lower()

    def test_default_instruction_for_ambiguous(self):
        """Ambiguous query type should return default instruction."""
        instruction = _get_system_instruction("ambiguous")
        assert instruction == _get_system_instruction(None)

    def test_instructions_differ_from_default(self):
        """Type-specific instructions should differ from default."""
        default = _get_system_instruction(None)
        factual = _get_system_instruction("factual")
        procedural = _get_system_instruction("procedural")
        comparative = _get_system_instruction("comparative")

        # All should be different from default
        assert factual != default
        assert procedural != default
        assert comparative != default

        # All should be different from each other
        assert len({default, factual, procedural, comparative}) == 4


class TestConfidenceCalculationEnd2End:
    """End-to-end tests for confidence calculation in realistic scenarios."""

    def test_factual_query_high_confidence(self):
        """Factual query with single strong source should reach HIGH."""
        chunks = [
            _make_chunk("ch1", "Annual leave is 20 days per year.", score=0.92)
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        assert confidence == "HIGH"

    def test_procedural_query_step_coverage(self):
        """Procedural query needs multiple chunks for step coverage."""
        chunks = [
            _make_chunk(
                "ch1",
                "Step 1: Fill out the leave request form",
                score=0.78,
            ),
            _make_chunk(
                "ch2",
                "Step 2: Submit to your manager for approval",
                score=0.75,
            ),
            _make_chunk(
                "ch3",
                "Step 3: HR will process within 2 business days",
                score=0.72,
            ),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="procedural",
            grounding_status="supported",
        )
        assert confidence in ["HIGH", "MODERATE"]

    def test_comparative_query_both_items(self):
        """Comparative query with evidence for both items should be HIGH."""
        chunks = [
            _make_chunk(
                "ch1",
                "Vacation policy: 20 working days annual leave",
                score=0.88,
            ),
            _make_chunk(
                "ch2",
                "Sick leave policy: 10 days per year, requires doctor's note",
                score=0.85,
            ),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="comparative",
            grounding_status="supported",
            comparative_coverage="both_covered",
        )
        assert confidence == "HIGH"

    def test_weak_evidence_low_confidence(self):
        """Weak evidence should result in LOW confidence."""
        chunks = [
            _make_chunk("ch1", "May be related to leaves", score=0.35),
            _make_chunk("ch2", "Possibly relevant", score=0.32),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        assert confidence == "LOW"


class TestCitationExtractionEnd2End:
    """End-to-end tests for citation extraction in realistic scenarios."""

    def test_extract_citations_from_complete_answer(self):
        """Extract citations from a realistic generated answer."""
        chunks = [
            _make_chunk(
                "ch1",
                "Remote work is allowed 2 days per week",
            ),
            _make_chunk(
                "ch2",
                "You need manager approval for remote work arrangements",
            ),
        ]
        context = ContextPackage(
            question="What is the remote work policy?",
            rewritten_query="What is the remote work policy?",
            selected_chunks=chunks,
        )
        answer = (
            "The company allows remote work [S1] 2 days per week. "
            "You need [S2] manager approval for remote work arrangements."
        )

        citations = extract_citations(answer, context, None, "MODERATE")

        assert len(citations) == 2
        assert citations[0].chunk_id == "ch1"
        assert citations[1].chunk_id == "ch2"
        assert "Remote work" in citations[0].excerpt
        assert "manager approval" in citations[1].excerpt

    def test_citations_with_unsupported_claims(self):
        """Citations should be extracted even with unsupported claims."""
        chunks = [
            _make_chunk("ch1", "Factual information from document"),
        ]
        context = ContextPackage(
            question="Tell me about policies",
            rewritten_query="Tell me about policies",
            selected_chunks=chunks,
        )
        answer = "[S1] is factually supported while some claims are not."

        grounding = GroundingResult(
            status="partially_supported",
            unsupported_claims=["some claims are not supported"],
        )

        citations = extract_citations(answer, context, grounding, "MODERATE")

        assert len(citations) == 1
        assert citations[0].chunk_id == "ch1"

    def test_malformed_sources_gracefully_handled(self):
        """Answer with unknown source IDs should still extract valid citations."""
        chunks = [
            _make_chunk("ch1", "Real evidence"),
            _make_chunk("ch2", "More evidence"),
        ]
        context = ContextPackage(
            question="Question",
            rewritten_query="Question",
            selected_chunks=chunks,
        )
        answer = "Some text [S1] valid, [S99] invalid, [S2] also valid"

        citations = extract_citations(answer, context, None, "HIGH")

        assert len(citations) == 2
        assert citations[0].chunk_id == "ch1"
        assert citations[1].chunk_id == "ch2"


class TestConfidenceGradesWithGrounding:
    """Test confidence grades as constrained by grounding status."""

    def test_supported_enables_high(self):
        """Supported grounding with strong evidence should enable HIGH."""
        chunks = [
            _make_chunk("ch1", "Strong evidence", score=0.88),
            _make_chunk("ch2", "More evidence", score=0.85),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )
        assert confidence == "HIGH"

    def test_partial_grounding_caps_at_moderate(self):
        """Partial grounding should never reach HIGH."""
        chunks = [
            _make_chunk("ch1", "Very strong evidence", score=0.95),
            _make_chunk("ch2", "Also very strong", score=0.92),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="partially_supported",
        )
        assert confidence in ["MODERATE", "LOW"]
        assert confidence != "HIGH"

    def test_unsupported_forces_low(self):
        """Unsupported grounding should always force LOW."""
        chunks = [
            _make_chunk("ch1", "Excellent evidence", score=0.99),
            _make_chunk("ch2", "Perfect evidence", score=0.98),
            _make_chunk("ch3", "More perfect evidence", score=0.97),
        ]
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="procedural",
            grounding_status="unsupported",
        )
        assert confidence == "LOW"


class TestQueryTypeConfidenceDifferences:
    """Test how confidence differs for same evidence with different query types."""

    def test_single_chunk_factual_vs_procedural(self):
        """Single chunk reaches HIGH for factual, LOW for procedural."""
        chunks = [_make_chunk("ch1", "Some information", score=0.85)]

        factual_conf = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )

        procedural_conf = calculate_confidence(
            chunks=chunks,
            query_type="procedural",
            grounding_status="supported",
        )

        assert factual_conf == "HIGH"  # Single strong chunk OK for factual
        assert procedural_conf == "LOW"  # Single chunk insufficient for procedural

    def test_multi_chunk_evidence_handling(self):
        """Different query types handle multi-chunk evidence differently."""
        chunks = [
            _make_chunk("ch1", "Information 1", score=0.65),
            _make_chunk("ch2", "Information 2", score=0.62),
        ]

        factual_conf = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )

        procedural_conf = calculate_confidence(
            chunks=chunks,
            query_type="procedural",
            grounding_status="supported",
        )

        # Both should recognize multi-chunk coverage
        assert factual_conf in ["HIGH", "MODERATE"]
        assert procedural_conf in ["HIGH", "MODERATE", "LOW"]


class TestRealWorldScenarios:
    """Test realistic HR/IT policy Q&A scenarios."""

    def test_hr_policy_question(self):
        """Realistic HR policy question scenario."""
        chunks = [
            _make_chunk(
                "hr_remote_policy",
                "Remote work policy: Employees can work remotely up to 2 days per week "
                "with manager approval. Must maintain core hours 10am-3pm.",
                score=0.91,
            ),
        ]
        context = ContextPackage(
            question="Can I work from home?",
            rewritten_query="What is the remote work policy?",
            selected_chunks=chunks,
        )

        # Simulate generated answer
        answer = "Yes, employees can work remotely [S1] up to 2 days per week with manager approval."

        # Calculate confidence
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="factual",
            grounding_status="supported",
        )

        # Extract citations
        grounding = GroundingResult(
            status="supported",
            supported_claims=["can work remotely up to 2 days per week"],
        )
        citations = extract_citations(answer, context, grounding, confidence)

        assert confidence == "HIGH"
        assert len(citations) == 1
        assert "remotely" in citations[0].excerpt.lower()

    def test_it_procedure_question(self):
        """Realistic IT procedure question scenario."""
        chunks = [
            _make_chunk(
                "it_reset_step1",
                "To reset your password: 1. Go to company portal",
                score=0.82,
            ),
            _make_chunk(
                "it_reset_step2",
                "2. Click 'Forgot Password' link",
                score=0.80,
            ),
            _make_chunk(
                "it_reset_step3",
                "3. Follow email verification steps",
                score=0.78,
            ),
        ]
        context = ContextPackage(
            question="How do I reset my password?",
            rewritten_query="How do I reset my password?",
            selected_chunks=chunks,
        )

        # Calculate confidence
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="procedural",
            grounding_status="supported",
        )

        assert confidence in ["HIGH", "MODERATE"]

    def test_policy_comparison_question(self):
        """Realistic policy comparison question scenario."""
        chunks = [
            _make_chunk(
                "vacation_policy",
                "Vacation leave: 20 days per calendar year, can carry over 5 days",
                score=0.88,
            ),
            _make_chunk(
                "sick_leave_policy",
                "Sick leave: 10 days per year, requires medical certificate if >3 consecutive days",
                score=0.86,
            ),
        ]
        context = ContextPackage(
            question="What's the difference between vacation and sick leave?",
            rewritten_query="Compare vacation leave and sick leave policies",
            selected_chunks=chunks,
        )

        # Calculate confidence
        confidence = calculate_confidence(
            chunks=chunks,
            query_type="comparative",
            grounding_status="supported",
            comparative_coverage="both_covered",
        )

        # Extract citations
        answer = (
            "Vacation leave provides [S1] 20 days per year, while "
            "sick leave offers [S2] 10 days per year"
        )
        grounding = GroundingResult(status="supported")
        citations = extract_citations(answer, context, grounding, confidence)

        assert confidence == "HIGH"
        assert len(citations) == 2