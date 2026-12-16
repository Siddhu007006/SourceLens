"""LangGraph node functions — one per workflow stage.

Each node takes a ``GraphState`` dict and returns a partial dict to update
the state.  Nodes are kept small and focused on a single responsibility.
"""

import time
from typing import Optional

from app.core.config import settings
from app.core.exceptions import EmptyQueryError, QueryTooLongError
from app.core.logging import log_event
from app.agents.clarification import ClarificationAgent
from app.agents.conversation_memory import ConversationMemoryAgent
from app.agents.query_understanding import QueryUnderstandingAgent
from app.agents.retrieval import RetrievalAgent
from app.agents.response_generation import ResponseGenerationAgent
from app.graph.state import GraphState
from app.models.responses import Citation
from app.models.workflow import (
    ContextPackage,
    GroundingResult,
    RerankedChunk,
    RetrievedCandidate,
    WorkflowEvent,
    SufficiencyResult,
)
from app.generation.confidence import calculate_confidence, calculate_confidence_with_score
from app.generation.comparative_coverage import assess_comparative_coverage
from app.generation.sufficiency import check_evidence_sufficiency as check_sufficiency

# Agent factories intentionally create request-local helpers. In particular, the
# retrieval helper must reload FAISS metadata so uploads/deletions become visible.
def _get_retrieval_agent() -> RetrievalAgent:
    return RetrievalAgent()


def _get_memory_agent() -> ConversationMemoryAgent:
    return ConversationMemoryAgent()


def _get_query_agent() -> QueryUnderstandingAgent:
    return QueryUnderstandingAgent()


def _get_clarification_agent() -> ClarificationAgent:
    return ClarificationAgent()


def _get_response_agent() -> ResponseGenerationAgent:
    return ResponseGenerationAgent()


def _event(state: GraphState, stage: str, message: str, **data) -> WorkflowEvent:
    return WorkflowEvent(stage=stage, message=message, data=data)


# ---------------------------------------------------------------------------
# Agent nodes: conversation memory and clarification
# ---------------------------------------------------------------------------

def load_conversation(state: GraphState) -> dict:
    start = time.perf_counter()
    from app.storage.clarification_state import ClarificationStateStore, ClarificationStatus
    conversation_id = state.get("conversation_id", "")
    history = []
    pending = None
    if conversation_id:
        history = _get_memory_agent().load_relevant(conversation_id, state.get("original_question", ""))
        store = ClarificationStateStore()
        store.expire_stale(max_age_hours=24)
        pending = store.load(conversation_id)
        if pending and pending.status != ClarificationStatus.PENDING:
            pending = None
    latency_ms = (time.perf_counter() - start) * 1000
    log_event(
        "Conversation and clarification state loaded",
        request_id=state.get("request_id"),
        stage="conversation_memory",
        message_count=len(history),
        latency_ms=round(latency_ms, 2),
    )
    return {
        "conversation_history": history,
        "pending_clarification_state": pending,
        "original_document_scope": pending.document_ids if pending else state.get("document_ids"),
        "events": [_event(state, "conversation_memory", "Conversation and clarification state loaded", message_count=len(history), latency_ms=round(latency_ms, 2))],
    }


def process_clarification_response(state: GraphState) -> dict:
    from app.agents.multi_part_analyzer import analyze_query
    from app.storage.clarification_state import ClarificationStateStore, ClarificationStatus

    pending = state.get("pending_clarification_state")
    if not pending or pending.status != ClarificationStatus.PENDING:
        return {"pending_clarification_state": None, "clarification_required": False}
    store = ClarificationStateStore()
    user_response = state["original_question"].strip()
    if user_response.lower().rstrip(".!?") in {"cancel", "never mind", "nevermind", "forget it", "start over"}:
        store.cancel(pending.conversation_id)
        return {"pending_clarification_state": None, "clarification_required": False,
                "clarification_question": None, "answer": "Clarification cancelled. You can ask a new question.",
                "citations": [], "grounding_status": "unsupported", "confidence": "LOW",
                "clarification_cancelled": True,
                "events": [_event(state, "clarification_response", "Clarification cancelled")]}
    # Preserve every response, rather than just the most recent one.
    refined = "\n".join([pending.original_query, *pending.clarification_responses, user_response]).strip()
    history = state.get("conversation_history", [])
    analysis = analyze_query(refined, history)
    decision = _get_clarification_agent().analyze_with_multi_part(refined, history, None, analysis)
    pending.clarification_responses.append(user_response)
    pending.turn_count += 1
    pending.refined_query = refined
    pending.requirements = decision.requirements
    pending.clarification_question = decision.clarification_question or ""
    store.update(pending)
    return {
        "refined_query": refined,
        "multi_part_analysis": analysis,
        "clarification_decision": decision,
        "clarification_required": decision.clarification_required,
        "clarification_question": decision.clarification_question,
        "pending_clarification_state": pending,
        "document_ids": pending.document_ids or None,
        "events": [_event(state, "clarification_response", "Processed clarification response", resolved=not decision.clarification_required)],
    }


def clarification_check(state: GraphState) -> dict:
    required, question = _get_clarification_agent().analyze(
        state.get("original_question", ""), state.get("conversation_history", [])
    )
    return {
        "clarification_required": required,
        "clarification_question": question,
        "events": [_event(state, "clarification", "Clarification required" if required else "Query sufficiently specified")],
    }


def handle_clarification(state: GraphState) -> dict:
    answer = state.get("clarification_question") or "Could you clarify what topic or document you are referring to?"
    return {
        "answer": answer,
        "citations": [],
        "grounding_status": "clarification_required",
        "confidence": "LOW",
        "clarification_required": True,  # M3.1: Ensure clarification flag is set
        "events": [_event(state, "clarification", "Clarification question prepared")],
    }


def save_conversation(state: GraphState) -> dict:
    start = time.perf_counter()
    from app.storage.clarification_state import ClarificationStateStore
    conversation_id = state.get("conversation_id", "")
    question = state.get("original_question", "").strip()
    answer = state.get("answer", "").strip()
    classification = state.get("query_classification")
    if conversation_id and question and answer:
        # Extract entities from question and answer for better context resolution
        memory_agent = _get_memory_agent()
        question_entities = memory_agent._extract_entities_from_text(question)
        answer_entities = memory_agent._extract_entities_from_text(answer)
        all_entities = list(set(question_entities | answer_entities))

        _get_memory_agent().save_exchange(conversation_id, question, answer, metadata={
            "refined_query": state.get("refined_query"),
            "document_ids": list(dict.fromkeys(c.document_id for c in state.get("citations", []))) or state.get("document_ids") or [],
            "grounding_status": state.get("grounding_status"),
            "confidence": state.get("confidence"),
            "query_type": classification.query_type if classification else None,
            "clarification_question": state.get("clarification_question") if state.get("clarification_required") else None,
            "entities": all_entities,
        })
    latency_ms = (time.perf_counter() - start) * 1000
    log_event(
        "Conversation exchange saved",
        request_id=state.get("request_id"),
        stage="conversation_memory",
        latency_ms=round(latency_ms, 2),
    )
    if state.get("refined_query") and state.get("pending_clarification_state") and not state.get("clarification_required"):
        ClarificationStateStore().resolve(conversation_id)
        return {"pending_clarification_state": None, "events": [_event(state, "conversation_memory", "Conversation exchange saved; clarification resolved", latency_ms=round(latency_ms, 2))]}
    return {"events": [_event(state, "conversation_memory", "Conversation exchange saved", latency_ms=round(latency_ms, 2))]}


# ---------------------------------------------------------------------------
# Node: validate_query
# ---------------------------------------------------------------------------


def validate_query(state: GraphState) -> dict:
    start = time.perf_counter()
    question = state.get("original_question", "").strip()
    if not question:
        raise EmptyQueryError()
    if len(question) > settings.max_query_length:
        raise QueryTooLongError(
            f"Query length {len(question)} exceeds maximum {settings.max_query_length}."
        )
    latency_ms = (time.perf_counter() - start) * 1000
    log_event(
        "Query validated",
        request_id=state.get("request_id"),
        stage="validate_query",
        latency_ms=round(latency_ms, 2),
    )
    return {
        "retry_count": state.get("retry_count", 0),
        "events": [
            _event(state, "validate_query", "Query validated", length=len(question), latency_ms=round(latency_ms, 2))
        ],
    }


# ---------------------------------------------------------------------------
# Node: rewrite_query
# ---------------------------------------------------------------------------




# M3.1 Query Classification Node
def classify_query_node(state: GraphState) -> dict:
    start = time.perf_counter()
    from app.generation import query_classifier
    from app.agents.multi_part_analyzer import analyze_query
    from app.storage.clarification_state import ClarificationStateStore, ClarificationState, ClarificationRequirement

    question = state.get("refined_query") or state["original_question"]
    history = state.get("conversation_history", [])
    document_context = {}
    if state.get("document_ids"):
        from app.storage.documents import DocumentStore
        documents = DocumentStore()
        names = []
        for doc_id in state["document_ids"]:
            doc = documents.get_document(doc_id)
            if doc:
                name = doc.get("filename") if isinstance(doc, dict) else getattr(doc, "filename", None)
                if name:
                    names.append(name)
        document_context = {"selected_documents": names}
    # Keep provider errors explicit instead of pretending the request is factual.
    classification = query_classifier.classify_query(question, history, document_context) if document_context else query_classifier.classify_query(question, history)
    analysis = state.get("multi_part_analysis") if state.get("refined_query") else None
    if analysis is None:
        # B4 Optimization: Skip multi-part analysis for simple single-intent queries
        # Heuristic: short queries without "and", "or", "compare", "difference" are likely single-part
        normalized = question.lower().strip()
        simple_indicators = [" and ", " or ", " compare ", " difference ", " vs ", " versus "]
        is_simple = (
            len(normalized.split()) <= 6 and  # Short query
            not any(indicator in normalized for indicator in simple_indicators) and  # No multi-part indicators
            not normalized.endswith("?") or  # Either no question mark or simple question
            len(normalized.split()) <= 4  # Very short if it ends with ?
        )

        if is_simple:
            # Create simple single-part analysis without LLM call
            analysis = {
                "is_multi_part": False,
                "total_requirements": 1,
                "requirements": [
                    {
                        "aspect": "query_content",
                        "question": None,
                        "is_clear": True,
                        "depends_on": None,
                        "analysis": "Simple single-intent query detected"
                    }
                ]
            }
            log_event("Skipping multi-part analysis for simple query", request_id=state.get("request_id"), stage="classify_query", query=question[:50])
        else:
            analysis = analyze_query(question, history, document_context)
    decision = _get_clarification_agent().analyze_with_multi_part(question, history, document_context, analysis)
    classifier_requires = classification.clarification_required or classification.routing == "clarification"
    required = decision.clarification_required or classifier_requires
    follow_up = None
    if required:
        follow_up = (decision.clarification_question if decision.is_multi_part else
                     classification.clarification_question if classifier_requires else decision.clarification_question)
        follow_up = follow_up or decision.clarification_question
    if required:
        follow_up = follow_up or "Could you clarify which topic you mean?"
        requirements = decision.requirements if decision.clarification_required else [ClarificationRequirement(aspect="query_subject", question=follow_up)]
        pending = state.get("pending_clarification_state")
        if state.get("conversation_id"):
            store = ClarificationStateStore()
            if pending:
                pending.requirements = requirements
                pending.clarification_question = follow_up
                store.update(pending)
            else:
                pending = ClarificationState(conversation_id=state["conversation_id"], original_query=question,
                                             document_ids=state.get("document_ids") or [], requirements=requirements,
                                             clarification_question=follow_up)
                store.start_episode(pending)
    else:
        pending = state.get("pending_clarification_state")
    latency_ms = (time.perf_counter() - start) * 1000
    log_event(
        "Query classified and analyzed",
        request_id=state.get("request_id"),
        stage="classify_query",
        query_type=classification.query_type,
        clarification_required=required,
        latency_ms=round(latency_ms, 2),
    )
    return {
        "query_classification": classification, "multi_part_analysis": analysis,
        "clarification_decision": decision, "clarification_required": required,
        "clarification_question": follow_up, "pending_clarification_state": pending,
        "events": [_event(state, "classify_query", "Query classified and analyzed", query_type=classification.query_type, clarification_required=required, latency_ms=round(latency_ms, 2))],
    }


def rewrite_query(state: GraphState) -> dict:
    """Rewrite the query for better retrieval, or fall back to the original."""
    start = time.perf_counter()
    original = state.get("refined_query") or state["original_question"]
    document_ids = state.get("document_ids")
    retry_count = state.get("retry_count", 0)

    if not settings.query_rewrite_enabled:
        latency_ms = (time.perf_counter() - start) * 1000
        return {
            "rewritten_question": original,
            "rewrite_reason": "Rewriting disabled by configuration.",
            "rewrite_applied": False,
            "events": [_event(state, "rewrite_query", "Rewriting disabled", latency_ms=round(latency_ms, 2))],
        }

    # B4 Optimization: Skip rewrite for clear, well-formed queries
    # Heuristic: queries without pronouns, with specific terminology, and clear structure
    normalized = original.lower().strip()
    pronouns = {'it', 'they', 'them', 'that', 'this', 'those', 'these', 'its', 'he', 'she', 'they'}
    has_pronoun = any(word in pronouns for word in normalized.split())
    has_specific_terms = any(len(word) > 4 for word in normalized.split())  # Has specific terms
    is_clear = not has_pronoun and has_specific_terms and len(normalized.split()) >= 3

    if is_clear and retry_count == 0:
        latency_ms = (time.perf_counter() - start) * 1000
        # Skip rewrite for clear queries on first attempt
        return {
            "rewritten_question": original,
            "rewrite_reason": "Query is clear and well-formed, no rewrite needed.",
            "rewrite_applied": False,
            "events": [_event(state, "rewrite_query", "Query not rewritten (clear query)", latency_ms=round(latency_ms, 2))],
        }

    try:
        result = _get_query_agent().run(
            original, document_ids=document_ids,
            history=state.get("conversation_history", []), retry_count=retry_count
        )
        rewritten = result.rewritten_query or original
        applied = rewritten.strip().lower() != original.strip().lower()
        latency_ms = (time.perf_counter() - start) * 1000
        log_event(
            "Query rewritten" if applied else "Query not rewritten",
            request_id=state.get("request_id"),
            stage="rewrite_query",
            latency_ms=round(latency_ms, 2),
        )
        return {
            "rewritten_question": rewritten,
            "rewrite_reason": result.reason,
            "rewrite_applied": applied,
            "events": [
                _event(
                    state,
                    "rewrite_query",
                    "Query rewritten" if applied else "Query not rewritten",
                    original=original,
                    rewritten=rewritten,
                    reason=result.reason,
                    latency_ms=round(latency_ms, 2),
                )
            ],
        }
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        log_event(
            "Query rewrite failed, using original",
            level="WARNING",
            request_id=state.get("request_id"),
            stage="rewrite_query",
            error=str(exc),
            latency_ms=round(latency_ms, 2),
        )
        return {
            "rewritten_question": original,
            "rewrite_reason": f"Rewrite failed, using original query.",
            "rewrite_applied": False,
            "events": [
                _event(
                    state,
                    "rewrite_query",
                    "Rewrite failed, falling back",
                    error=str(exc),
                    latency_ms=round(latency_ms, 2),
                )
            ],
        }


# ---------------------------------------------------------------------------
# Node: retrieve_candidates
# ---------------------------------------------------------------------------


def retrieve_candidates(state: GraphState) -> dict:
    agent = _get_retrieval_agent()
    query = state.get("rewritten_question") or state["original_question"]
    document_ids = state.get("document_ids")
    start = time.perf_counter()

    try:
        candidates = agent.retrieve(query=query, document_ids=document_ids)
    except Exception as exc:
        import logging
        logger = logging.getLogger("app.graph.nodes")
        logger.error(f"Retrieval failed: {exc}", exc_info=True)
        log_event(
            "Retrieval failed, returning empty list",
            request_id=state.get("request_id"),
            stage="retrieve_candidates",
            error=str(exc),
        )
        return {
            "retrieved_candidates": [],
            "events": [
                _event(
                    state,
                    "retrieve_candidates",
                    "Retrieval failed",
                    error=str(exc),
                )
            ],
        }

    latency_ms = (time.perf_counter() - start) * 1000
    log_event(
        "Retrieval completed",
        request_id=state.get("request_id"),
        stage="retrieve_candidates",
        candidate_count=len(candidates),
        latency_ms=round(latency_ms, 2),
    )
    return {
        "retrieved_candidates": candidates,
        "events": [
            _event(
                state,
                "retrieve_candidates",
                "Retrieval completed",
                candidate_count=len(candidates),
                latency_ms=round(latency_ms, 2),
            )
        ],
    }


# ---------------------------------------------------------------------------
# Node: rerank_candidates
# ---------------------------------------------------------------------------


def rerank_candidates(state: GraphState) -> dict:
    agent = _get_retrieval_agent()
    query = state.get("rewritten_question") or state["original_question"]
    candidates: list[RetrievedCandidate] = state.get("retrieved_candidates", [])
    start = time.perf_counter()
    try:
        reranked = agent.rerank(query=query, candidates=candidates)
    except Exception as exc:
        import logging
        logger = logging.getLogger('app.graph.nodes')
        logger.error(f'Reranking failed: {exc}', exc_info=True)
        log_event(
            'Reranking failed, returning original candidates',
            request_id=state.get('request_id'),
            stage='rerank_candidates',
            error=str(exc),
        )
        # Fallback: return original candidates as reranked
        return {
            'reranked_chunks': candidates,
            'events': [
                _event(
                    state,
                    'rerank_candidates',
                    'Reranking failed, using original order',
                    error=str(exc),
                    reranked_count=len(candidates),
                )
            ],
        }

    latency_ms = (time.perf_counter() - start) * 1000
    log_event(
        "Reranking completed",
        request_id=state.get("request_id"),
        stage="rerank_candidates",
        reranked_count=len(reranked),
        latency_ms=round(latency_ms, 2),
    )
    return {
        "reranked_chunks": reranked,
        "events": [
            _event(
                state,
                "rerank_candidates",
                "Reranking completed",
                reranked_count=len(reranked),
                latency_ms=round(latency_ms, 2),
            )
        ],
    }


# ---------------------------------------------------------------------------
# Node: filter_context
# ---------------------------------------------------------------------------


def filter_context(state: GraphState) -> dict:
    start = time.perf_counter()
    agent = _get_retrieval_agent()
    reranked: list[RerankedChunk] = state.get("reranked_chunks", [])
    question = state.get("refined_query") or state["original_question"]
    rewritten = state.get("rewritten_question") or question
    document_ids = state.get("document_ids")
    try:
        context = agent.build_context(question, rewritten, reranked, document_ids)
        latency_ms = (time.perf_counter() - start) * 1000
        log_event(
            "Context filtered",
            request_id=state.get("request_id"),
            stage="filter_context",
            selected_count=len(context.selected_chunks),
            latency_ms=round(latency_ms, 2),
        )
    except Exception as e:
        latency_ms = (time.perf_counter() - start) * 1000
        # Graceful degradation: return empty context if filtering fails
        log_event(
            "Context filtering failed",
            request_id=state.get("request_id"),
            stage="filter_context",
            error=str(e),
            latency_ms=round(latency_ms, 2),
        )
        context = ContextPackage(
            question=question,
            rewritten_query=rewritten,
            selected_chunks=[],
            total_tokens=0,
            source_metadata=[]
        )
    return {
        "context": context,
        "events": [
            _event(
                state,
                "filter_context",
                "Context filtered",
                selected_count=len(context.selected_chunks),
                latency_ms=round(latency_ms, 2),
            )
        ],
    }

# ---------------------------------------------------------------------------
# Node: check_context_quality
# ---------------------------------------------------------------------------


def check_evidence_sufficiency(state: GraphState) -> dict:
    """Check if the retrieved evidence is sufficient to answer the question.

    This is a pre-generation check to determine if we should generate an answer
    or abstain/partial-answer.
    """
    context = state.get("context")
    if not context or not context.selected_chunks:
        return {
            "sufficiency_result": SufficiencyResult(
                sufficiency="insufficient",
                supported_requirements=[],
                unsupported_requirements=[state.get("original_question", "")],
                reasoning="No evidence was retrieved.",
            ),
            "events": [
                _event(
                    state,
                    "check_evidence_sufficiency",
                    "Evidence sufficiency checked (no chunks)",
                    sufficiency="insufficient",
                )
            ],
        }

    start = time.perf_counter()
    try:
        sufficiency_result = check_sufficiency(context)
        latency_ms = (time.perf_counter() - start) * 1000
        log_event(
            "Evidence sufficiency checked",
            request_id=state.get("request_id"),
            stage="check_evidence_sufficiency",
            sufficiency=sufficiency_result.sufficiency,
            latency_ms=round(latency_ms, 2),
        )
    except Exception as e:
        # Fail-closed: treat as insufficient if check fails
        log_event(
            "Evidence sufficiency check failed",
            request_id=state.get("request_id"),
            stage="check_evidence_sufficiency",
            error=str(e),
        )
        sufficiency_result = SufficiencyResult(
            sufficiency="insufficient",
            supported_requirements=[],
            unsupported_requirements=[state.get("original_question", "")],
            reasoning=f"Sufficiency check failed: {str(e)}",
        )
        latency_ms = 0

    return {
        "sufficiency_result": sufficiency_result,
        "events": [
            _event(
                state,
                "check_evidence_sufficiency",
                "Evidence sufficiency checked",
                sufficiency=sufficiency_result.sufficiency,
                latency_ms=round(latency_ms, 2),
            )
        ],
    }


def check_context_quality(state: GraphState) -> dict:
    """Check if the context has enough evidence. The routing is handled by edges."""
    context = state.get("context")
    sufficient = context is not None and len(context.selected_chunks) > 0
    log_event(
        "Context quality checked",
        request_id=state.get("request_id"),
        stage="check_context_quality",
        sufficient=sufficient,
    )
    return {
        "events": [
            _event(
                state,
                "check_context_quality",
                "Context quality checked",
                sufficient=sufficient,
                selected_count=len(context.selected_chunks) if context else 0,
            )
        ],
    }


# ---------------------------------------------------------------------------
# Node: generate_answer
# ---------------------------------------------------------------------------


def generate_answer_node(state: GraphState) -> dict:
    context: ContextPackage = state["context"]
    start = time.perf_counter()
    try:
        answer = _get_response_agent().generate(context)
        latency_ms = (time.perf_counter() - start) * 1000
        log_event(
            "Answer generated",
            request_id=state.get("request_id"),
            stage="generate_answer",
            latency_ms=round(latency_ms, 2),
        )
    except Exception as e:
        # Graceful degradation: return empty string if generation fails
        log_event(
            "Answer generation failed",
            request_id=state.get("request_id"),
            stage="generate_answer",
            error=str(e),
        )
        answer = ""
        latency_ms = 0
    return {
        "answer": answer,
        "events": [
            _event(
                state,
                "generate_answer",
                "Answer generated",
                latency_ms=round(latency_ms, 2),
            )
        ],
    }


# ---------------------------------------------------------------------------
# Node: check_grounding
# ---------------------------------------------------------------------------


def check_grounding_node(state: GraphState) -> dict:
    context: ContextPackage = state["context"]
    answer = state.get("answer", "")
    start = time.perf_counter()
    try:
        grounding_result = _get_response_agent().verify(context, answer)
        latency_ms = (time.perf_counter() - start) * 1000
        log_event(
            "Grounding checked",
            request_id=state.get("request_id"),
            stage="check_grounding",
            grounding_status=grounding_result.status,
            latency_ms=round(latency_ms, 2),
        )
    except Exception as e:
        # Fail-closed: return unsupported status if verification fails
        log_event(
            "Grounding verification failed",
            request_id=state.get("request_id"),
            stage="check_grounding",
            error=str(e),
        )
        grounding_result = GroundingResult(
            status="unsupported",
            reasons=["Grounding verification failed"],
            citations=[]
        )
        latency_ms = 0
    return {
        "grounding_result": grounding_result,
        "grounding_status": grounding_result.status,
        "events": [
            _event(
                state,
                "check_grounding",
                "Grounding checked",
                status=grounding_result.status,
                latency_ms=round(latency_ms, 2),
            )
        ],
    }

# ---------------------------------------------------------------------------
# Node: prepare_response
# ---------------------------------------------------------------------------


def prepare_response(state: GraphState) -> dict:
    context: ContextPackage = state["context"]
    citations: list[Citation] = []
    for item in context.selected_chunks:
        excerpt = item.chunk.text[:300]
        if len(item.chunk.text) > 300:
            excerpt += "..."
        citations.append(
            Citation(
                document_id=item.chunk.document_id,
                filename=item.chunk.filename,
                page_number=item.chunk.page_number,
                section=item.chunk.section,
                chunk_id=item.chunk.chunk_id,
                excerpt=excerpt,
            )
        )
    log_event(
        "Response prepared",
        request_id=state.get("request_id"),
        stage="prepare_response",
        citation_count=len(citations),
    )

    # M4.3 B1: Detect abstention responses and override grounding/confidence
    from app.generation.abstention_detector import is_abstention_response
    answer = state.get("answer", "")
    is_abstention = is_abstention_response(answer)

    # Calculate both categorical and numeric confidence based on evidence quality
    query_type = state.get("query_classification", {})
    if hasattr(query_type, "query_type"):
        query_type_str = query_type.query_type
    else:
        query_type_str = query_type.get("query_type", "factual") if isinstance(query_type, dict) else "factual"

    grounding_status = state.get("grounding_status", "supported")

    # Override grounding and confidence for abstention responses
    if is_abstention:
        grounding_status = "insufficient_context"
        log_event(
            "Abstention detected, overriding grounding",
            request_id=state.get("request_id"),
            stage="prepare_response",
            original_grounding=state.get("grounding_status"),
        )

    comparative_coverage = None
    if query_type_str == "comparative":
        try:
            coverage = assess_comparative_coverage(state.get("refined_query") or state["original_question"], context)
            comparative_coverage = coverage.status
        except Exception as exc:
            log_event("Comparative coverage failed", level="WARNING", error=str(exc))
            comparative_coverage = "unknown"

    confidence_level, confidence_score = calculate_confidence_with_score(
        chunks=context.selected_chunks,
        query_type=query_type_str,
        grounding_status=grounding_status,
        comparative_coverage=comparative_coverage,
    )

    # Override confidence to LOW for abstention responses
    if is_abstention:
        confidence_level = "LOW"
        confidence_score = 0.1  # Low confidence score for abstention

    return {
        "citations": citations,
        "confidence": confidence_level,
        "answer_confidence_score": confidence_score,
        "grounding_status": grounding_status,  # Override state grounding_status for abstention
        "events": [
            _event(
                state,
                "prepare_response",
                "Response prepared",
                citation_count=len(citations),
                abstention_detected=is_abstention,
            )
        ],
    }


# ---------------------------------------------------------------------------
# Node: handle_insufficient_context
# ---------------------------------------------------------------------------


def handle_insufficient_context(state: GraphState) -> dict:
    """Terminal node for when context is insufficient after all retries."""
    log_event(
        "Insufficient context — returning safe response",
        request_id=state.get("request_id"),
        stage="handle_insufficient_context",
        retry_count=state.get("retry_count", 0),
    )

    # Check if we have sufficiency results for more informative messages
    sufficiency_result = state.get("sufficiency_result")

    if sufficiency_result and sufficiency_result.unsupported_requirements:
        if sufficiency_result.sufficiency == "partial":
            # Partial sufficiency: some requirements are supported
            supported_parts = ", ".join(sufficiency_result.supported_requirements or [])
            unsupported_parts = ", ".join(sufficiency_result.unsupported_requirements)
            if supported_parts:
                answer = (
                    f"The available information partially addresses your question. "
                    f"The following could be answered: {supported_parts}. "
                    f"However, the information is missing for: {unsupported_parts}. "
                    f"The loaded knowledge base does not contain sufficient information to fully answer your question."
                )
            else:
                answer = (
                    f"The loaded knowledge base does not contain sufficient information to answer your question about "
                    f"{unsupported_parts}. Based on the available documents, this information is not available."
                )
        else:
            # Fully insufficient
            unsupported_parts = ", ".join(sufficiency_result.unsupported_requirements)
            answer = (
                f"The loaded knowledge base does not contain sufficient information to answer your question about "
                f"{unsupported_parts}. Based on the available documents, this information is not available."
            )
    else:
        # Fallback message
        answer = (
            "The loaded knowledge base does not contain sufficient information to answer your question. "
            "The retrieved documents do not address this topic."
        )

    return {
        "answer": answer,
        "grounding_status": "insufficient_context",
        "confidence": "LOW",
        "grounding_result": GroundingResult(
            status="unsupported",
            reasons=["No sufficient context was found after retrieval and reranking."],
        ),
        "citations": [],
        "events": [
            _event(
                state,
                "handle_insufficient_context",
                "Insufficient context response prepared",
                retry_count=state.get("retry_count", 0),
            )
        ],
    }


# ---------------------------------------------------------------------------
# Node: handle_unsupported_grounding
# ---------------------------------------------------------------------------

def handle_unsupported_grounding(state: GraphState) -> dict:
    """Return a safe abstention when grounding cannot be established."""

    log_event(
        "Unsupported grounding — returning safe abstention",
        request_id=state.get("request_id"),
        stage="handle_unsupported_grounding",
        retry_count=state.get("retry_count", 0),
    )

    previous_result: GroundingResult | None = state.get("grounding_result")
    reasons = previous_result.reasons if previous_result else []

    safe_result = GroundingResult(
        status="unsupported",
        reasons=reasons or [
            "The generated answer could not be fully supported by retrieved evidence."
        ],
        supported_claims=[],
        unsupported_claims=(
            previous_result.unsupported_claims if previous_result else []
        ),
    )

    return {
        "answer": (
            "I couldn't verify a sufficiently supported answer from the "
            "provided documents. Please upload relevant documents or "
            "rephrase your question."
        ),
        "grounding_status": "insufficient_context",
        "confidence": "LOW",
        "grounding_result": safe_result,
        "citations": [],
        "events": [
            _event(
                state,
                "handle_unsupported_grounding",
                "Safe abstention response prepared",
                retry_count=state.get("retry_count", 0),
            )
        ],
    }