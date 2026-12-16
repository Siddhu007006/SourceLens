# Provider Mocking Utilities for M2.4 E2E Tests

## Overview

The `mock_providers.py` module provides reusable, deterministic test utilities for mocking external AI provider responses (Gemini API) while preserving actual LangGraph orchestration in E2E tests.

## Design Principles

1. **Mock external providers only** - Never mock workflow nodes or LangGraph execution
2. **Return properly structured responses** - Match Gemini API format exactly
3. **Support all query types and grounding statuses** - Comprehensive coverage
4. **Enable deterministic E2E testing** - No real API calls, predictable results
5. **Handle singleton lifecycle correctly** - Work with module-level `_get_client()` patterns

## Available Mock Decorators

### 1. `@mock_classification()`

Mocks query classification responses.

**Parameters:**
- `query_type`: "factual", "procedural", "comparative", or "ambiguous"
- `confidence`: Classification confidence (0.0-1.0), default 0.95
- `routing`: "retrieval" or "clarification" (auto-determined if None)
- `clarification_required`: Whether clarification needed (auto-set for ambiguous)
- `reason`: Explanation for classification
- `clarification_question`: Question text for ambiguous queries

**Example:**
```python
@mock_classification(query_type="factual", confidence=0.95)
def test_factual_query(hr_indexed_docs):
    wf = build_workflow()
    state = wf.run(question="What is the annual leave entitlement?")
    assert state["query_classification"]["query_type"] == "factual"
```

### 2. `@mock_generation()`

Mocks response generation.

**Parameters:**
- `answer`: Generated answer text with citation markers [S1], [S2], etc.

**Example:**
```python
@mock_generation(answer="The leave entitlement is 20 days [S1].")
def test_generation(hr_indexed_docs):
    wf = build_workflow()
    state = wf.run(question="What is X?")
    assert "20 days" in state["answer"]
```

### 3. `@mock_grounding()`

Mocks grounding verification responses.

**Parameters:**
- `status`: "supported", "partially_supported", or "unsupported"
- `supported_claims`: List of claims backed by evidence (auto-generated if None)
- `unsupported_claims`: List of claims not backed by evidence (auto-generated if None)
- `reasons`: Explanations for grounding assessment (auto-generated if None)

**Example:**
```python
@mock_grounding(
    status="supported",
    supported_claims=["The annual leave is 20 days"],
)
def test_grounding(hr_indexed_docs):
    wf = build_workflow()
    state = wf.run(question="What is X?")
    assert state["grounding_status"] == "supported"
```

### 4. `@mock_query_rewriter()`

Mocks query rewriting responses.

**Parameters:**
- `rewritten_query`: Rewritten query text (defaults to generic if None)
- `reason`: Explanation for rewriting decision

**Example:**
```python
@mock_query_rewriter(rewritten_query="annual leave entitlement policy")
def test_rewriting(hr_indexed_docs):
    wf = build_workflow()
    state = wf.run(question="How many days off?")
    assert "annual leave" in state["rewritten_question"]
```

### 5. `@mock_comparative_coverage()`

Mocks comparative coverage assessment.

**Parameters:**
- `item_a`: First comparison item
- `item_b`: Second comparison item
- `identifiable`: Whether both items could be identified
- `item_a_chunks`: Chunk IDs covering item A
- `item_b_chunks`: Chunk IDs covering item B
- `coverage_per_chunk`: Per-chunk coverage dict (overrides item_a/b_chunks if provided)

**Example:**
```python
@mock_comparative_coverage(
    item_a="annual leave",
    item_b="parental leave",
    item_a_chunks=["hr-c1", "hr-c2"],
    item_b_chunks=["hr-c4", "hr-c5"],
)
def test_comparative(hr_indexed_docs):
    wf = build_workflow()
    state = wf.run(question="Compare A and B")
    assert state["coverage_status"] == "both_covered"
```

### 6. `@mock_full_workflow()`

Convenience decorator that applies all provider mocks at once.

**Parameters:**
- `classification_kwargs`: Dict of arguments for mock_classification
- `generation_answer`: Answer text for mock_generation
- `grounding_kwargs`: Dict of arguments for mock_grounding
- `rewriter_kwargs`: Dict of arguments for mock_query_rewriter

**Note:** This decorator cannot be used in tests where `conftest.py`'s `_mock_gemini` fixture (autouse=True) is active, as it creates conflicting patches. Use individual decorators instead, or disable the autouse fixture.

## Decorator Stacking

For complete E2E tests, stack multiple decorators in this order (bottom to top):

```python
@mock_grounding(status="supported")
@mock_generation(answer="The answer is 20 days [S1].")
@mock_query_rewriter(rewritten_query="annual leave entitlement")
@mock_classification(query_type="factual", confidence=0.95)
def test_full_workflow(hr_indexed_docs):
    wf = build_workflow()
    state = wf.run(question="What is the annual leave?")

    assert "20 days" in state["answer"]
    assert state["grounding_status"] == "supported"
    assert len(state["citations"]) > 0
```

## Interaction with conftest.py

The `conftest.py` file contains an `autouse=True` fixture `_mock_gemini` that patches all provider `_get_client()` functions with default mocks. The decorators in `mock_providers.py` override these defaults for specific tests.

**How it works:**
1. `conftest.py` patches all clients at test session start
2. Individual test decorators override specific client behavior
3. After test completes, the override is removed and conftest defaults restore

**Important:** Do not manually reset module-level `_CLIENT` singletons - the patching system handles this automatically.

## Testing the Mocks

The `test_mock_providers.py` file contains comprehensive tests validating:
- ? All mock decorators return correctly structured responses
- ? Mocks match Gemini API format
- ? Mocks are properly isolated between tests
- ? Required fields are present in all responses
- ? Auto-generated defaults work correctly
- ? Query type-specific behaviors work

**Run tests:**
```bash
pytest tests/test_mock_providers.py -v  # 24 tests
```

## Usage in Phase 2 E2E Tests

Phase 2 will add HR Policy E2E tests using these mocking utilities:

```python
@mock_classification(query_type="factual", confidence=0.95)
@mock_generation(answer="The annual leave entitlement is 20 days per year [S1].")
@mock_grounding(status="supported")
def test_hr_factual_annual_leave(hr_indexed_docs):
    """Test factual query about annual leave entitlement."""
    wf = build_workflow()
    state = wf.run(
        question="What is the annual leave entitlement?",
        document_ids=["hr-policy-001"],
    )

    # Semantic assertions
    assert "20 days" in state["answer"]
    assert len(state["citations"]) > 0
    assert state["confidence"] in ["HIGH", "MODERATE"]
    assert state["grounding_status"] == "supported"
```

## File Locations

- **Mock utilities:** `backend/tests/mock_providers.py` (430 lines)
- **Mock tests:** `backend/tests/test_mock_providers.py` (490 lines)
- **Shared fixtures:** `backend/tests/conftest.py` (existing, with `_mock_gemini` autouse fixture)

## Test Count Reconciliation

**Baseline (pre-M2.4):** 274 tests
**T1.1 (HR fixtures):** +9 tests = 283 total
**T1.2 (IT fixtures):** +8 tests = 291 total
**T1.3 (Provider mocks):** +24 tests = **315 total**

**Verification:**
```bash
pytest tests/ --collect-only -q  # Shows "315 tests collected"
pytest tests/ -q --tb=no         # Shows "315 passed"
```

**Test order independence verified:**
```bash
# Order 1: fixtures ? mocks
pytest tests/test_m2_4_end_to_end.py tests/test_mock_providers.py -q
# 41 passed ?

# Order 2: mocks ? fixtures
pytest tests/test_mock_providers.py tests/test_m2_4_end_to_end.py -q
# 41 passed ?
```

## Singleton Isolation Strategy

The mocking system handles module-level `_CLIENT` singletons through Python's `unittest.mock.patch`:

1. **Patch targets `_get_client` functions**, not the global `_CLIENT` variable
2. **Each test gets a fresh MagicMock** that returns configured responses
3. **After test completes**, patch context exits and original function restores
4. **No manual singleton reset needed** - patching handles isolation automatically

This approach:
- ? Works with lazy initialization (clients created on first use)
- ? Prevents cross-test contamination
- ? Supports concurrent test execution
- ? Avoids race conditions with singleton state
- ? Compatible with pytest fixtures and autouse patterns

## Next Steps

**Phase 1 Complete:** T1.1, T1.2, T1.3 ?
**Phase 2 Next:** HR Policy E2E Tests (T2.1-T2.6)
- T2.1: HR Factual Query
- T2.2: HR Procedural Query
- T2.3: HR Comparative Query
- T2.4: HR Ambiguous Query
- T2.5: HR Follow-up Query
- T2.6: HR Unavailable Information

Each Phase 2 test will use the fixtures (T1.1) and mocking utilities (T1.3) created in Phase 1.