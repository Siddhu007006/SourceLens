"""Shared test fixtures and provider mocks.

All automated tests mock the Gemini API calls so they run without a real
API key.  Live retrieval evaluation is run separately using the labelled sample dataset.
"""

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

FAKE_DIM = 768


class _FakeEmbedding:
    def __init__(self, values):
        self.values = values


class _FakeEmbedResult:
    def __init__(self, embeddings):
        self.embeddings = embeddings


def _make_fake_embed_result(texts):
    """Return a fake ``embed_content`` result with ``.embeddings`` list."""
    if isinstance(texts, str):
        texts = [texts]
    embeddings = []
    for t in texts:
        rng = np.random.RandomState(hash(str(t)) % (2**32 - 1))
        embeddings.append(_FakeEmbedding(rng.randn(FAKE_DIM).astype(np.float32).tolist()))
    return _FakeEmbedResult(embeddings)


@pytest.fixture(autouse=True)
def _isolate_storage(tmp_path, monkeypatch):
    """Redirect all storage to a temp directory so tests don't touch real data."""
    monkeypatch.setattr("app.core.config.settings.storage_dir", str(tmp_path / "storage"))
    monkeypatch.setattr("app.core.config.settings.index_dir", str(tmp_path / "index"))
    monkeypatch.setattr("app.core.config.settings.local_index_dir", str(tmp_path / "index" / "local"))
    monkeypatch.setattr("app.core.config.settings.conversation_db_path", str(tmp_path / "storage" / "conversations.sqlite3"))
    yield

@pytest.fixture(autouse=True)
def _mock_gemini(tmp_path, monkeypatch):
    """Mock Gemini and isolate rate-limit accounting during tests."""

    from app.retrieval.rate_limiter import EmbeddingRateLimiter

    test_limiter = EmbeddingRateLimiter(
        rpm_limit=1_000_000,
        tpm_limit=1_000_000_000,
        rpd_limit=1_000_000_000,
        state_path=tmp_path / "test_embedding_usage.json",
    )

    # Tests must never consume the production quota tracker.
    monkeypatch.setattr(
        "app.retrieval.embeddings._RATE_LIMITER",
        test_limiter,
    )

    with patch("app.retrieval.embeddings._get_client") as c1, \
         patch("app.generation.generator._get_client") as c2, \
         patch("app.generation.grounding._get_client") as c3, \
         patch("app.generation.query_rewriter._get_client") as c4, \
         patch("app.generation.query_classifier._get_client") as c5, \
         patch("app.agents.multi_part_analyzer._get_client") as c6, \
         patch("app.generation.comparative_coverage._CLIENT", new=MagicMock()) as coverage_client, \
         patch("app.generation.sufficiency._get_client") as c7:

        # Unconfigured comparison coverage must fail closed, never call live Gemini.
        coverage_client.models.generate_content.return_value = MagicMock(text="{}")
        for mock_client in (c1, c2, c3, c4, c5, c6, c7):
            client = MagicMock()
            client.models.embed_content.side_effect = (
                lambda model, contents, config=None:
                    _make_fake_embed_result(contents)
            )
            client.models.generate_content.return_value = MagicMock(
                text="This is a grounded answer. [S1]"
            )
            mock_client.return_value = client

        c3.return_value.models.generate_content.return_value = MagicMock(
            text=json.dumps({
                "status": "supported",
                "supported_claims": ["claim 1"],
                "unsupported_claims": [],
                "reasons": ["All claims are backed by evidence."],
            })
        )

        c4.return_value.models.generate_content.return_value = MagicMock(
            text=json.dumps({
                "rewritten_query": "rewritten query",
                "reason": "Improved for retrieval.",
            })
        )

        # M3.1: Query classifier mock - correctly extract contents from kwargs
        def classify_mock(*args, **kwargs):
            # Contents is passed as keyword arg: contents=prompt
            prompt_text = kwargs.get('contents', '')
            if not prompt_text and args:
                # Fallback to positional if needed
                for arg in args:
                    if isinstance(arg, str) and len(arg) > 0:
                        prompt_text = arg
                        break

            prompt_lower = str(prompt_text).lower()

            # Detect unresolved references
            unresolved_patterns = ["what about it", "what about that", "what about this"]
            has_unresolved = any(pattern in prompt_lower for pattern in unresolved_patterns)

            # Check if conversation history is present in the prompt
            # If history exists, the query classifier should be able to resolve references
            has_conversation_history = "recent conversation context:" in prompt_lower

            if has_unresolved and not has_conversation_history:
                # Ambiguous query without context
                result = {"query_type": "ambiguous", "confidence": 0.7, "routing": "clarification",
                         "clarification_required": True, "reason": "Query contains unresolved reference",
                         "clarification_question": "Could you clarify what you are referring to?"}
            else:
                # Clear query or unresolved reference with conversation history to resolve it
                result = {"query_type": "factual", "confidence": 0.9, "routing": "retrieval",
                         "clarification_required": False, "reason": "Clear factual query", "clarification_question": None}

            return MagicMock(text=json.dumps(result))

        c5.return_value.models.generate_content = MagicMock(wraps=classify_mock)

        # M3.1: Multi-part analyzer mock - context-aware like query_classifier
        def multi_part_mock(*args, **kwargs):
            prompt_text = kwargs.get("contents", "")
            if not prompt_text and args:
                for arg in args:
                    if isinstance(arg, str) and len(arg) > 0:
                        prompt_text = arg
                        break

            prompt_lower = str(prompt_text).lower()

            # Detect ambiguous patterns
            unresolved_patterns = ["what about it", "what about that", "what about this"]
            has_unresolved = any(pattern in prompt_lower for pattern in unresolved_patterns)
            has_conversation_history = "recent conversation context:" in prompt_lower or "conversation history:" in prompt_lower or "\nhistory:" in prompt_lower

            if has_unresolved and not has_conversation_history:
                # Ambiguous query - requirement is NOT clear
                result = {"is_multi_part": False, "total_requirements": 1,
                         "requirements": [{"aspect": "query_subject", "question": "What policy or topic are you referring to?",
                                         "is_clear": False, "depends_on": None, "analysis": "Unresolved reference"}]}
            else:
                # Clear query
                result = {"is_multi_part": False, "total_requirements": 1,
                         "requirements": [{"aspect": "query_subject", "question": None,
                                         "is_clear": True, "depends_on": None, "analysis": "Clear"}]}

            return MagicMock(text=json.dumps(result))

        c6.return_value.models.generate_content = MagicMock(wraps=multi_part_mock)

        # Evidence sufficiency mock - always return sufficient for E2E tests
        # (Individual tests can override if needed for specific scenarios)
        c7.return_value.models.generate_content.return_value = MagicMock(
            text=json.dumps({
                "sufficiency": "sufficient",
                "supported_requirements": ["query requirements"],
                "unsupported_requirements": [],
                "reasoning": "Evidence contains sufficient information"
            })
        )

        yield

@pytest.fixture
def fake_embedding_dim():
    return FAKE_DIM