const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000/api/v1";

export type KnowledgeDocument = {
  document_id: string;
  filename: string;
  file_type: "pdf" | "docx" | "txt" | "csv";
  chunk_count: number;
  size_bytes: number;
  created_at: string;
  domain?: string | null;
};

export type Citation = {
  document_id: string;
  filename: string;
  page_number: number | null;
  section: string | null;
  chunk_id: string;
  excerpt: string;
};

export type ChunkTransparency = {
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_number: number | null;
  section: string | null;
  text: string;
  retrieval_score: number;
  rerank_score: number | null;
  was_cited: boolean;
  citation_markers: string[];
};

export type TransparencyPanel = {
  retrieved_chunks: ChunkTransparency[];
  reranked_chunks: ChunkTransparency[];
  selected_chunks: ChunkTransparency[];
  cited_chunks: ChunkTransparency[];
};

export type QueryResult = {
  _request_document_scope?: { document_id?: string | null; document_ids?: string[] | null };
  conversation_id: string | null;
  clarification_required: boolean;
  confidence: "HIGH" | "MODERATE" | "LOW";
  /** Optional numeric application confidence, normalized to [0,1]. Never derive it from the tier. */
  answer_confidence_score?: number | null;
  answer: string;
  citations: Citation[];
  grounding_status: "supported" | "partially_supported" | "unsupported" | "insufficient_context" | "clarification_required";
  query_type: string | null;
  query_classification_confidence: number | null;
  retrieval_metadata: {
    candidate_count: number;
    reranked_count: number;
    selected_count: number;
    rewrite_applied: boolean;
    rewritten_query: string | null;
    rewrite_reason: string | null;
    retry_count: number;
  };
  transparency: TransparencyPanel | null;
};

// Conversation types
export type ConversationListItem = {
  conversation_id: string;
  title: string | null;
  created_at: string;
  updated_at: string;
  message_count: number;
  document_count: number;
  first_query_preview: string | null;
};

export type ConversationTurn = {
  turn_index: number;
  created_at?: string;
  question: string;
  response: QueryResult;
};

export type ConversationDetail = {
  conversation_id: string;
  title: string | null;
  created_at: string;
  updated_at: string;
  message_count: number;
  turns: ConversationTurn[];
};

export type DocumentConversationLink = {
  conversation_id: string;
  title: string;
  last_query: string | null;
  updated_at: string | null;
};

// Analytics types for M4.1
export type AnalyticsOverview = {
  total_queries: number;
  resolved_queries: number;
  unanswered_queries: number;
  low_confidence_responses: number;
  clarification_frequency: number;
  mean_numeric_confidence: number | null;
  identified_knowledge_gaps: number;
  query_activity_trend: Array<{ date: string; count: number }>;
  confidence_trend: Array<{ date: string; mean_confidence: number | null }>;
};

export type QueryEventSummary = {
  event_id: string;
  conversation_id: string | null;
  turn_index: number | null;
  original_query: string;
  refined_query: string | null;
  timestamp: string;
  knowledge_domain: string | null;
  query_type: string | null;
  classification_confidence: number | null;
  resolution_path: string | null;
  clarification_required: boolean;
  clarification_outcome: string | null;
  retrieved_count: number;
  reranked_count: number;
  selected_count: number;
  cited_count: number;
  confidence_level: string | null;
  numeric_confidence_score: number | null;
  grounding_status: string | null;
  resolution_status: string;
  processing_duration_ms: number | null;
  retrieval_retry_count: number;
  query_rewrite_applied: boolean;
};

export type QueryAnalytics = {
  classification_distribution: Record<string, number>;
  resolution_outcome_distribution: Record<string, number>;
  common_resolution_paths: Array<{ path: string; count: number }>;
  frequent_queries: Array<{ original_query: string; frequency: number; first_occurrence: string; latest_occurrence: string }>;
  recurring_themes: Array<{ theme_name: string; query_count: number; first_occurrence: string; latest_occurrence: string; sample_queries: string[] }>;
  clarification_statistics: { total: number; by_domain: Record<string, number> };
  recent_queries: QueryEventSummary[];
};

export type KnowledgeGap = {
  gap_id: string;
  topic: string;
  knowledge_domain: string | null;
  query_frequency: number;
  insufficient_evidence_count: number;
  low_confidence_count: number;
  retrieval_relevance_avg: number | null;
  supporting_documents: number;
  first_occurrence: string;
  latest_occurrence: string;
  detection_timestamp: string;
  explanation: string;
  query_references: QueryEventSummary[];
};

export type KnowledgeGapSummary = {
  total_gaps: number;
  gaps_by_domain: Record<string, number>;
  gaps: KnowledgeGap[];
};

export type RetrievalQualityMetrics = {
  retrieval_success_rate: number;
  insufficient_evidence_rate: number;
  retrieved_chunks_total: number;
  reranked_chunks_total: number;
  selected_chunks_total: number;
  cited_chunks_total: number;
  mean_cosine_similarity: number | null;
  answer_confidence_trend: Array<{ date: string; mean_confidence: number | null }>;
  grounding_distribution: Record<string, number>;
  mean_query_latency_ms: number | null;
};

export type DomainAnalytics = {
  domain: string;
  document_count: number;
  query_volume: number;
  resolution_outcomes: Record<string, number>;
  mean_confidence: number | null;
  knowledge_gaps: number;
};

async function readError(response: Response): Promise<Error> {
  try {
    const body = await response.json();
    return new Error(body?.error?.message ?? (typeof body?.detail === "string" ? body.detail : undefined) ?? `Request failed (${response.status})`);
  } catch {
    return new Error(`Request failed (${response.status})`);
  }
}

export async function getDocuments(): Promise<KnowledgeDocument[]> {
  const response = await fetch(`${API_BASE}/documents`, { cache: "no-store" });
  if (!response.ok) throw await readError(response);
  const body = await response.json();
  return body.documents as KnowledgeDocument[];
}

export async function uploadDocument(file: File): Promise<void> {
  const form = new FormData();
  form.append("file", file);
  const response = await fetch(`${API_BASE}/documents/upload`, { method: "POST", body: form });
  if (!response.ok) throw await readError(response);
}

export async function deleteDocument(documentId: string): Promise<void> {
  const response = await fetch(`${API_BASE}/documents/${documentId}`, { method: "DELETE" });
  if (!response.ok) throw await readError(response);
}

export async function getDocumentDomain(documentId: string): Promise<string | null> {
  const response = await fetch(`${API_BASE}/documents/${documentId}/domain`, { cache: "no-store" });
  if (!response.ok) throw await readError(response);
  const body = await response.json();
  return body.domain as string | null;
}

export async function setDocumentDomain(documentId: string, domain: string | null): Promise<void> {
  const response = await fetch(`${API_BASE}/documents/${documentId}/domain`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ domain }),
  });
  if (!response.ok) throw await readError(response);
}

export async function askKnowledgeBase(
  question: string,
  conversationId: string,
  documentIds?: string[],
  includeTransparency = true,
): Promise<QueryResult> {
  const response = await fetch(`${API_BASE}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      conversation_id: conversationId,
      include_transparency: includeTransparency,
      ...(documentIds?.length ? { document_ids: documentIds } : {}),
    }),
  });
  if (!response.ok) throw await readError(response);
  return await response.json() as QueryResult;
}

// Conversation API methods
export async function getConversations(limit = 100, offset = 0): Promise<ConversationListItem[]> {
  const response = await fetch(`${API_BASE}/conversations?limit=${limit}&offset=${offset}`, { cache: "no-store" });
  if (!response.ok) throw await readError(response);
  const body = await response.json();
  return body.conversations as ConversationListItem[];
}

export async function getConversationDetail(conversationId: string): Promise<ConversationDetail> {
  const response = await fetch(`${API_BASE}/conversations/${conversationId}`, { cache: "no-store" });
  if (!response.ok) throw await readError(response);
  return await response.json() as ConversationDetail;
}

export async function updateConversationTitle(conversationId: string, title: string): Promise<void> {
  const response = await fetch(`${API_BASE}/conversations/${conversationId}/title`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  if (!response.ok) throw await readError(response);
}

export async function deleteConversation(conversationId: string): Promise<void> {
  const response = await fetch(`${API_BASE}/conversations/${conversationId}`, { method: "DELETE" });
  if (!response.ok) throw await readError(response);
}

export async function getDocumentConversations(documentId: string): Promise<DocumentConversationLink[]> {
  const response = await fetch(`${API_BASE}/documents/${documentId}/conversations`, { cache: "no-store" });
  if (!response.ok) throw await readError(response);
  const body = await response.json();
  return body.conversations as DocumentConversationLink[];
}