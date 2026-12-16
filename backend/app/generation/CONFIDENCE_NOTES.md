# Confidence Calculation Framework — Design & Implementation Notes

## Overview

The confidence calculation module (`confidence.py`) provides a heuristic assessment of answer reliability based on evidence quality, query type, and grounding verification.

**Confidence Levels:**
- **HIGH** — Strong evidence appropriate for the query type, grounding supported
- **MODERATE** — Adequate evidence with caveats or partial grounding
- **LOW** — Weak evidence, insufficient coverage, or unsupported grounding

**Important:** Confidence is a heuristic estimate, NOT a guarantee of accuracy.

---

## Design Principles

### 1. FAISS Scores Are Similarity Measures, Not Probabilities

FAISS (Facebook AI Similarity Search) returns L2-normalized cosine similarity scores in range [0.0, 1.0]:

```
Score 0.9 ≠ "90% confident"
Score 0.9 = "These vectors are very similar in embedding space"
```

**Key Insight:** High similarity does not guarantee semantic relevance. Example:
- Document: "The company provides [S1] vacation policy of 20 days"
- Query: "What is the salary?"
- FAISS Score: 0.85 (high similarity due to common words)
- Semantic Match: NO (document irrelevant to query)

**Therefore:** We categorize scores instead of treating them as probabilities:
- Strong: ≥0.6 (highly similar, likely relevant)
- Moderate: 0.4-0.6 (reasonably similar, possibly relevant)
- Weak: <0.4 (low similarity, likely irrelevant)

---

### 2. Query-Type-Specific Evidence Requirements

Different query types have different evidence needs:

**Factual Queries** ("What is annual leave?")
- Single strong chunk sufficient (definition/fact)
- Example: "Annual leave is 20 days per year" [0.92] → HIGH confidence
- Rationale: Facts are typically contained in single sentences/paragraphs

**Procedural Queries** ("How do I request leave?")
- Multiple chunks required (need step coverage)
- Example:
  - [S1] "Step 1: Fill form" [0.78]
  - [S2] "Step 2: Submit to manager" [0.75]
  - [S3] "Step 3: HR approval" [0.72]
  - Result: HIGH confidence (all steps covered)
- Rationale: Procedures need comprehensive step-by-step coverage

**Comparative Queries** ("What's the difference between vacation and sick leave?")
- Multiple chunks required, evidence for BOTH items mandatory
- Example with both items: [0.88, 0.85] → HIGH
- Example missing one item: [0.95] (only vacation) → LOW
- Rationale: Comparisons need information about all compared items

**Default/Ambiguous Queries**
- Generic rules applied
- Fallback when query type unclear
- Conservative: Higher evidence bar than factual

---

### 3. Grounding Status as Hard Constraint

Grounding verification checks if answer is actually supported by evidence:

**Supported** ✅
- All factual claims in answer are backed by evidence
- Confidence can reach HIGH based on evidence quality
- Optimal scenario

**Partially Supported** ⚠️
- Some claims backed, others not
- Confidence CAPPED at MODERATE (never HIGH)
- Conservative approach: unsupported claims cannot be "credible"

**Unsupported** ❌
- Answer contradicts or extends beyond evidence
- Confidence FORCED to LOW (non-negotiable)
- Safety measure against hallucination

**Example:**
```
Evidence: "Annual leave is 20 days"
Answer: "Annual leave is 20 days and can be carried over"
Grounding: Partially Supported (second part unsupported)
Confidence: MODERATE (even if evidence score is 0.95)
```

---

### 4. FAISS Score Categorization

Thresholds defined in `config.py`:

```python
confidence_faiss_strong_threshold = 0.6
confidence_faiss_moderate_threshold = 0.4
```

**Strong (≥0.6):**
- Vectors very similar in embedding space
- Likely captures relevant information
- Can support HIGH confidence alone (for factual)

**Moderate (0.4-0.6):**
- Moderate similarity
- May be relevant but should be combined with other factors
- Requires multiple chunks or specific query type handling

**Weak (<0.4):**
- Low similarity
- May be noise or low relevance
- Generally leads to LOW confidence

---

## Confidence Decision Tree

### Entry Points

```
Input: chunks (List[RerankedChunk]), query_type (str), grounding_status (str)
Output: "HIGH" | "MODERATE" | "LOW"
```

### Algorithm Flow

```
1. EMPTY CHECK
   if not chunks → return "LOW"

2. GROUNDING CHECK
   if grounding_status == "unsupported" → return "LOW" (forced)

3. SCORE EXTRACTION & CATEGORIZATION
   best_score = max(chunk.score for chunk in chunks)
   strong_count, moderate_count, weak_count = categorize_scores(chunks)

4. QUERY-TYPE-SPECIFIC LOGIC
   if query_type == "comparative":
       → Apply comparative rules
   elif query_type == "procedural":
       → Apply procedural rules
   elif query_type == "factual":
       → Apply factual rules
   else:
       → Apply default rules

5. PARTIAL GROUNDING CONSTRAINT
   Applied after type-specific logic:
   if grounding_status == "partially_supported" AND confidence == "HIGH":
       confidence = "MODERATE" (cap)
```

---

## Decision Rules by Query Type

### Factual Rules

```
Input: best_score, total_chunks, strong_count, grounding_status

HIGH Conditions:
  - best_score >= 0.8 AND grounding == "supported"
  - best_score >= 0.6 AND strong_count >= 1 AND grounding == "supported"

MODERATE Conditions:
  - best_score >= 0.4 AND grounding in ["supported", "partially_supported"]

LOW: Otherwise

Rationale:
  - Single very strong source sufficient (0.8+)
  - Or multiple moderate+ sources (0.6+ with 1+ strong)
  - Partial grounding may still be MODERATE
  - Conservative on weak evidence
```

**Examples:**
```
[0.95] + supported = HIGH ✅
[0.65, 0.63] + supported = HIGH ✅
[0.55] + partial = MODERATE ✅
[0.35] + supported = LOW ✅
[0.90] + unsupported = LOW ✅ (forced)
```

### Procedural Rules

```
Input: best_score, total_chunks, strong_count, moderate_count, grounding_status

Minimum Requirement:
  if total_chunks < 2 → LOW (need at least 2 steps)

HIGH Conditions:
  - total_chunks >= 3
  - best_score >= 0.7
  - grounding == "supported"

MODERATE Conditions:
  - total_chunks >= 2
  - best_score >= 0.5
  - grounding in ["supported", "partially_supported"]

LOW: Otherwise

Rationale:
  - Procedures need multiple steps
  - Strong coverage means 3+ chunks with 0.7+ best score
  - Partial grounding acceptable for MODERATE
```

**Examples:**
```
[0.75, 0.72, 0.70] + supported = HIGH ✅
[0.55, 0.52] + supported = MODERATE ✅
[0.80] (single) + supported = LOW ✅ (insufficient steps)
[0.75, 0.72, 0.70] + partial = MODERATE ✅ (capped)
```

### Comparative Rules

**Updated 2026-11-25:** Comparative confidence now includes **explicit coverage assessment** to validate that BOTH comparison items have evidence.

```
Input: best_score, total_chunks, strong_count, grounding_status, comparative_coverage

MANDATORY COVERAGE CHECK (runs FIRST):
  if comparative_coverage != "both_covered" ? LOW (forced)

  Coverage States:
    - "both_covered": Evidence found for both items ?
    - "item_a_only": Missing Item B ? LOW
    - "item_b_only": Missing Item A ? LOW
    - "neither": No evidence for either ? LOW
    - "unidentifiable": Cannot identify items ? LOW
    - None (not assessed): ? LOW

HIGH Conditions (after coverage check passes):
  - comparative_coverage == "both_covered"
  - best_score >= 0.6
  - total_chunks >= 2
  - grounding == "supported"

MODERATE Conditions (after coverage check passes):
  - comparative_coverage == "both_covered"
  - best_score >= 0.4
  - total_chunks >= 2
  - grounding in ["supported", "partially_supported"]

LOW: All other cases
```

**Rationale:**
  - **Coverage is mandatory**: Having 2+ chunks does NOT guarantee both items covered
  - **Fail-closed design**: Unverifiable coverage ? LOW (conservative)
  - **LLM-based assessment**: Uses structured output to identify items and assess chunk coverage
  - **Chunk ID validation**: Only references to actual selected_chunks accepted
  - **Explicit validation**: Prevents false-HIGH when only one item has evidence

**How Coverage Assessment Works:**

1. **Item Extraction** (LLM structured output):
   - Input: `"Compare vacation leave and sick leave"`
   - Output: `{item_a: "vacation leave", item_b: "sick leave", identifiable: true}`
   - Failure: `{identifiable: false}` ? `"unidentifiable"` ? LOW

2. **Chunk Coverage Assessment** (LLM per-chunk evaluation):
   - For each chunk: Does it discuss item_a? item_b? Both?
   - Returns: List of chunk IDs with coverage flags
   - Validation: All returned chunk IDs must exist in selected_chunks

3. **Coverage Aggregation**:
   - If ANY chunk covers item_a AND ANY chunk covers item_b ? `"both_covered"`
   - If only item_a covered ? `"item_a_only"` ? LOW
   - If only item_b covered ? `"item_b_only"` ? LOW
   - If neither covered ? `"neither"` ? LOW

**Examples:**

```
# Bug Case (FIXED)
chunks = [chunk_a1, chunk_a2, chunk_a3]  # All about vacation, none about sick leave
coverage = assess_comparative_coverage(query, context)  # ? "item_a_only"
confidence = calculate_confidence(chunks, "comparative", "supported", comparative_coverage="item_a_only")
# Result: LOW ? (CORRECT ? missing sick leave evidence)

# Valid Comparison
chunks = [chunk_vacation1, chunk_vacation2, chunk_sick1]  # Both items present
coverage = assess_comparative_coverage(query, context)  # ? "both_covered"
confidence = calculate_confidence(chunks, "comparative", "supported", comparative_coverage="both_covered")
# Result: HIGH ? (CORRECT ? both items have evidence)

# Ambiguous Query
query = "Which is better?"  # Items unclear
coverage = assess_comparative_coverage(query, context)  # ? "unidentifiable"
confidence = calculate_confidence(chunks, "comparative", "supported", comparative_coverage="unidentifiable")
# Result: LOW ? (CORRECT ? fail closed on ambiguity)
```

**Before Fix (Bug):**
```
[0.92, 0.88, 0.85] (only vacation) + supported = HIGH ? INCORRECT
```

**After Fix (Correct):**
```
[0.92, 0.88, 0.85] (only vacation) + "item_a_only" = LOW ?
[0.80, 0.75] (both items) + "both_covered" + supported = HIGH ?
[0.50, 0.48] (both items) + "both_covered" + supported = MODERATE ?
[0.80, 0.75] (both items) + "both_covered" + partial = MODERATE ? (capped)
[0.95] (unidentifiable items) + "unidentifiable" = LOW ?
```

**Limitations:**

1. **Adds Latency**: Coverage assessment requires 2 LLM calls (~500-1000ms)
   - Mitigation: Only runs for comparative query type

2. **Depends on LLM Accuracy**: Item extraction/assessment may fail
   - Mitigation: Fail-closed design (errors ? LOW), grounding provides second validation layer

3. **Single-Item Queries**: `"Tell me about vacation leave"` classified as comparative ? LOW
   - Mitigation: Query classification should mark as `"factual"`, not `"comparative"`

**Files:**
- Implementation: `backend/app/generation/comparative_coverage.py`
- Tests: `backend/tests/test_m2_3_comparative_coverage.py` (13 tests)
- Bug Fix Report: `M2_3_COMPARATIVE_COVERAGE_FIX_REPORT.md`


### Default Rules (No Query Type)

```
Input: best_score, total_chunks, grounding_status

HIGH Conditions:
  - best_score >= 0.7
  - total_chunks >= 2
  - grounding == "supported"

MODERATE Conditions:
  - best_score >= 0.4
  - total_chunks >= 2
  - grounding in ["supported", "partially_supported"]

LOW: Otherwise

Rationale:
  - Conservative when query type unknown
  - Require multiple chunks and high score
  - Avoid HIGH confidence without clear evidence profile
```

---

## Configuration Thresholds

Located in `backend/app/core/config.py`:

```python
# Factual queries
confidence_factual_strong_threshold = 0.8        # Very strong single source
confidence_factual_moderate_threshold = 0.6      # Moderate+ for multi-source

# Procedural queries
confidence_procedural_min_chunks = 2              # Minimum 2 steps
confidence_procedural_strong_threshold = 0.7     # Strong for multi-step
confidence_procedural_moderate_threshold = 0.5   # Moderate for multi-step

# Comparative queries
confidence_comparative_min_chunks_per_item = 1   # At least 1 for each item

# FAISS score categorization
confidence_faiss_strong_threshold = 0.6           # Very similar
confidence_faiss_moderate_threshold = 0.4        # Reasonably similar
```

**Tuning Guide:**

Increase thresholds if:
- Confidence too high compared to actual accuracy
- Many false positives for HIGH confidence
- Too many answers marked as HIGH

Decrease thresholds if:
- Confidence too conservative
- Many true answers marked as LOW
- System needs to be more confident

---

## Edge Cases & Error Handling

### Empty Chunks
```python
if not chunks:
    return "LOW"
```
Graceful: No evidence = no confidence

### Unknown Query Type
```python
if query_type not in ["factual", "procedural", "comparative"]:
    use default rules
```
Graceful: Falls back to conservative defaults

### Grounding Errors
```python
if grounding_status == "error":
    confidence reduced by one level
```
Graceful: Error in grounding doesn't crash, just reduces confidence

### Partial Grounding with HIGH Evidence
```python
if grounding_status == "partially_supported" and calculated_confidence == "HIGH":
    return "MODERATE"
```
Conservative: Never let unsupported claims reach HIGH

### All Chunks Below Threshold
```python
if best_score < weak_threshold:
    return "LOW"
```
Graceful: Weak evidence always = LOW

---

## Testing Strategy

### Unit Tests (33 tests)
- Each decision branch covered
- Boundary conditions tested (exact threshold values)
- Determinism verified (same input → same output)
- All query types tested

### Integration Tests (20 tests)
- End-to-end confidence calculations
- Real-world scenarios (HR/IT policies)
- Confidence with different grounding statuses
- Query-type interactions

### Edge Case Tests
- Empty chunks
- Zero scores
- Many chunks
- Ambiguous query types

---

## Performance Characteristics

| Operation | Time | Space | Scaling |
|-----------|------|-------|---------|
| Categorize scores | O(n) | O(1) | Linear with chunk count |
| Get best score | O(n) | O(1) | Linear with chunk count |
| Make decision | O(1) | O(1) | Constant |
| Total | O(n) | O(1) | Linear |

**Typical Performance:**
- 10 chunks: <0.5ms
- 50 chunks: <2ms
- 100 chunks: <4ms

Negligible overhead in query pipeline.

---

## Future Enhancements

### 1. Confidence Explanation
Add human-readable explanation:
```
"HIGH confidence: Single strong source (0.92) for factual query, fully supported"
"MODERATE confidence: Multiple moderate sources but partially supported"
"LOW confidence: Weak evidence (0.35) and unsupported grounding"
```

### 2. Per-Claim Confidence
Score individual claims independently and aggregate

### 3. Learned Thresholds
Train thresholds from actual usage data and accuracy feedback

### 4. Dynamic Adjustment
Vary thresholds based on:
- Document domain/type
- User expertise level
- Previous answer accuracy
- Time sensitivity

### 5. Confidence Calibration
Map confidence values to actual accuracy rates:
```
HIGH ≈ 85-95% accuracy (from historical data)
MODERATE ≈ 65-80% accuracy
LOW ≈ <60% accuracy
```

---

## Limitations & Disclaimers

1. **Heuristic, Not Deterministic**
   - Based on evidence signals, not formal verification
   - May not reflect true answer accuracy
   - Should be used as an indicator, not absolute measure

2. **FAISS Score Limitations**
   - Embedding-based similarity imperfect
   - May miss semantic relevance
   - Brittl to domain shifts

3. **Query Type Classification**
   - Confidence depends on correct classification
   - Ambiguous queries use conservative rules
   - Misclassification reduces confidence accuracy

4. **Grounding Verification**
   - Grounding model may have errors
   - Partial grounding conservative assumption
   - Doesn't catch subtle hallucinations

5. **Configuration Dependent**
   - Thresholds tuned for general HR/IT domain
   - May need adjustment for other domains
   - Deployment may require re-tuning

---

## References

- **Implementation:** `backend/app/generation/confidence.py`
- **Configuration:** `backend/app/core/config.py`
- **Tests:** `backend/tests/test_m2_3_confidence.py`
- **Design:** `M2_3_TECHNICAL_DESIGN_REVIEW.md`