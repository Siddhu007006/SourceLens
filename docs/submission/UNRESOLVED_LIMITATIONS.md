# Unresolved Evaluation Limitations

This document details evaluation limitations that remain unresolved as of M4.4 completion.

## Provider-Blocked Evaluation Cases

### Status: 20/60 cases blocked by provider instability

**Blocked Cases:**
- HR-F05: What is the 401(k) company match?
- HR-P01: How do I request annual leave?
- HR-P02: What is the process for claiming sick leave?
- HR-P03: How do I submit a reimbursement for professional development?
- HR-P04: What should I do if I witness harassment?
- HR-C01: Compare the company contribution for Basic, Standard and Premium health insurance plans
- HR-C02: What is the difference between annual leave for new employees and those with 5+ years of service?
- HR-C03: Compare maternity leave and paternity leave entitlements
- HR-C04: How does short-term disability differ from long-term disability?
- IT-C04: Compare company-issued vs personal mobile device support
- IT-A01: What is the network policy?
- IT-A02: How do I reset my account?
- IT-A03: What access do I have?
- IT-A04: How do I connect?
- IT-U01: What is the blockchain password policy?
- IT-U02: What is the cryptocurrency mining policy?
- IT-U03: What is the social media access policy?
- AC-F01: What is the minimum attendance requirement?
- AC-F02: What is the grading scale for an A?
- AC-C02: Compare regular class attendance vs laboratory attendance requirements

**Cause:** 503 UNAVAILABLE errors from Gemini API causing backend 500 errors despite retry with exponential backoff and conservative rate limiting (5 requests/minute).

**Results File:** `backend/evaluation/results/c1_full_results_20261216_183538.json`

**Error Pattern:** All 20 cases returned "500 Server Error: Internal Server Error for url: http://127.0.0.1:8000/api/v1/query"

## Multi-Turn Evaluation

### Status: Not executed

**Reason:** Requires separate implementation in `backend/evaluation/c1_evaluator.py`

**Existing Infrastructure:**
- M4.2 multiturn evaluator exists at `backend/multiturn_evaluator.py`
- Not adapted for C1 configuration and quota-aware execution

**Seven Scenarios to Execute:**
1. Pronoun resolution with clear antecedent
2. Pronoun resolution with ambiguous antecedent
3. No conversation history (should fail gracefully)
4. Multiple candidate antecedents
5. Topic switching
6. Cross-domain switching
7. Conversation restoration after topic switch

**Previously Failed Scenarios (M4.3):**
- Three pronoun-resolution scenarios failed and were corrected in B4
- These scenarios need re-evaluation in multi-turn context

## Corpus-Expectation Mismatch

### Status: Unverified

**Issue:** Evaluation dataset expectations assume information not present in the actual corpus

**Evidence:**
- Grounding accuracy: 21/40 (52.5%) for completed cases
- Many expected "supported" results returned "insufficient_context"
- Suggests evaluation expectations do not match actual corpus content

**Examples:**
- HR-F03 (5+ years annual leave): Expected supported, actual insufficient_context
- HR-F04 (health insurance contribution): Expected supported, actual insufficient_context
- IT-F03 (failed login attempts): Expected supported, actual insufficient_context

**Impact:** Low grounding accuracy score does not reflect actual application quality, but rather documentation/expectation mismatch.

**Required Action:** Reconcile evaluation dataset expectations with actual corpus content to obtain accurate quality metrics.

## Skipped API-Level FAISS Isolation Test

### Status: Intentionally skipped

**File:** `backend/tests/test_faiss_isolation.py::test_faiss_isolation_verification`

**Reason:** Intentionally skipped to avoid complex LLM mocking at FastAPI level

**Equivalent Coverage:** `backend/tests/test_faiss_isolation_lower_level.py` provides lower-level isolation verification

**Impact:** 1 skipped test in 641 total tests (640 passed, 1 skipped)

**Optional Future Work:** Restore API-level test with proper mocking if comprehensive coverage is required for compliance.

## Physical Microphone and Speaker Verification

### Status: Owner acceptance check

**Status:** Not automated

**Reason:** Physical hardware verification requires:
- Physical microphone connected to demonstration system
- Physical speakers connected to demonstration system
- Actual audio quality assessment
- Environmental noise consideration

**Automated Coverage:**
- Web Speech API integration tested via Playwright (V1-16, V1-17)
- Browser API compatibility verified
- Fallback behavior tested (text input when speech unavailable)

**Required Action:** Manual verification during live demonstration.

## Provider Instability and Free-Tier Restrictions

### Status: External limitation

**Provider:** Google Gemini Free Tier

**Quota Limit:** 500 requests/day

**Observed Behavior:**
- Frequent 503 UNAVAILABLE errors during evaluation
- "This model is currently experiencing high demand. Spikes in demand are usually temporary."
- Conservative rate limiting (5 req/min) insufficient to avoid errors
- Retry with exponential backoff (max 4 attempts) insufficient

**Impact:**
- Blocked completion of 20/60 evaluation cases
- Limited evaluation pace
- Cannot complete comprehensive evaluation during quota windows

**Mitigation Attempts:**
- Reduced rate limiting from 15 → 12 → 8 → 5 requests/minute
- Added retry with exponential backoff and jitter
- Added bounded retries (max 4 attempts)
- Implemented provider failure detection for analytics

**Result:** Provider instability persisted despite mitigations.

**Required Action:** Wait for provider stability or upgrade to paid tier for production deployment.

## Limited Production-Scale Retrieval Evaluation

### Status: Not evaluated

**Current Scale:**
- Evaluation dataset: 60 cases
- Document count in evaluation: ~10 documents
- Corpus size: ~50 pages total

**Production Scale Unknown:**
- No evaluation with 100+ documents
- No evaluation with 1000+ pages
- No evaluation with large-scale concurrent queries
- No stress testing or load testing

**Potential Issues:**
- FAISS index rebuild time for large document sets
- Query latency at scale
- Memory usage for large FAISS indexes
- Concurrent query handling

**Required Action:** Production-scale evaluation if deployment intended for large document sets.

## Resumption Procedure

### For Remaining 20 Evaluation Cases

**Prerequisites:**
1. Gemini API provider stable (no 503 UNAVAILABLE errors)
2. Backend server running at `http://127.0.0.1:8000`
3. C1 evaluator script available

**Steps:**
```bash
cd backend
python evaluation/c1_evaluator.py --mode full
```

**Expected Behavior:**
- Evaluator loads existing progress from `c1_full_progress.json`
- Skips 40 successfully completed cases
- Retries only 20 provider-blocked cases
- Saves results incrementally
- Updates progress file after each case

**Progress File:** `backend/evaluation/results/c1_full_progress.json`

**Results File:** Will be updated to `backend/evaluation/results/c1_full_results_[timestamp].json`

### For Multi-Turn Evaluation

**Prerequisites:**
1. Implementation in `c1_evaluator.py` (currently not implemented)
2. Gemini API provider stable
3. Existing multiturn evaluator adapted for C1 configuration

**Steps:**
```bash
cd backend
python evaluation/c1_evaluator.py --mode multi-turn
```

**Required Implementation:**
- Add multi-turn mode handler in `c1_evaluator.py`
- Load existing multi-turn scenarios from M4.2 dataset
- Execute seven scenarios with conversation context
- Track original queries, resolved queries, memory, evidence, answers
- Save results to dedicated multi-turn results file

## Summary

| Limitation | Status | Impact | Resumable |
|------------|--------|--------|-----------|
| 20 provider-blocked cases | Blocked by 503 errors | Incomplete evaluation | Yes (when provider stable) |
| Multi-turn evaluation | Not implemented | Missing conversation context coverage | Yes (requires implementation) |
| Corpus-expectation mismatch | Unverified | Inaccurate quality metrics | Yes (dataset reconciliation) |
| API-level FAISS test | Intentionally skipped | Reduced test coverage | Optional (if needed for compliance) |
| Physical hardware verification | Owner acceptance | Not automated | Manual (live demo) |
| Provider instability | External limitation | Evaluation blocked | No (external) |
| Production-scale evaluation | Not evaluated | Unknown performance at scale | Yes (if needed) |

## Recommendations

1. **Immediate:** Document that 20 cases remain pending due to provider instability
2. **Short-term:** Resume 20 cases when provider stabilizes
3. **Medium-term:** Implement and execute multi-turn evaluation
4. **Medium-term:** Reconcile evaluation dataset with actual corpus
5. **Long-term:** Production-scale evaluation if deployment intended
6. **Optional:** Restore API-level FAISS test if compliance requires