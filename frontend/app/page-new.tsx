"use client";

import { ChangeEvent, FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { Upload, MessageCircle, X, Mic, MicOff, Volume2, RefreshCw, ExternalLink, Loader2 } from "lucide-react";
import AnswerRenderer from "../components/AnswerRenderer";
import { askKnowledgeBase, deleteDocument, getDocuments, KnowledgeDocument, QueryResult, uploadDocument } from "@/lib/api";

type SpeechResult = { 0: { transcript: string }; isFinal: boolean };
type SpeechRecognitionLike = {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((event: { results: ArrayLike<SpeechResult> }) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
};
type SpeechWindow = Window & {
  SpeechRecognition?: new () => SpeechRecognitionLike;
  webkitSpeechRecognition?: new () => SpeechRecognitionLike;
};

type Turn = { question: string; result: QueryResult };
const SUPPORTED_FORMATS = ".pdf,.docx,.txt,.csv";

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function groundingLabel(status: QueryResult["grounding_status"]): string {
  const labels: Record<QueryResult["grounding_status"], string> = {
    supported: "Evidence supported",
    partially_supported: "Partially supported",
    unsupported: "Not fully verified",
    insufficient_context: "Insufficient evidence",
    clarification_required: "Clarification needed",
  };
  return labels[status];
}

function confidenceLabel(confidence: QueryResult["confidence"]): string | null {
  if (!confidence) return null;
  const labels: Record<NonNullable<QueryResult["confidence"]>, string> = {
    HIGH: "High confidence",
    MODERATE: "Moderate confidence",
    LOW: "Low confidence",
  };
  return labels[confidence];
}

function queryTypeLabel(queryType: string | null | undefined): string | null {
  if (!queryType) return null;
  const labels: Record<string, string> = {
    factual: 'Factual query',
    procedural: 'Procedural query',
    comparative: 'Comparative query',
    ambiguous: 'Ambiguous query',
  };
  return labels[queryType.toLowerCase()] || queryType;
}

function formatConfidencePercent(confidence: number | null | undefined): string | null {
  if (confidence === null || confidence === undefined) return null;
  return `${Math.round(confidence * 100)}%`;

}

// Helper to get user-friendly error messages
function getUserFriendlyError(err: unknown): string {
  if (!(err instanceof Error)) return "An unexpected error occurred.";

  const message = err.message.toLowerCase();

  if (message.includes("fetch") || message.includes("network")) {
    return "Network connection failed. Please check your connection and try again.";
  }
  if (message.includes("timeout")) {
    return "Request timed out. The server took too long to respond.";
  }
  if (message.includes("404") || message.includes("not found")) {
    return "Backend service not available. Please contact support.";
  }
  if (message.includes("500") || message.includes("internal")) {
    return "Server error occurred. Please try again later.";
  }
  if (message.includes("unauthorized") || message.includes("401")) {
    return "Authentication required. Please refresh and try again.";
  }

  return err.message;
}

// Helper to build citation marker map (matches backend extraction order)
function buildCitationMarkerMap(answer: string): Map<number, string> {
  const bracketPattern = /\[S\d+(?:\s*,\s*S\d+)*\]/g;
  const markers: string[] = [];
  const seenMarkers = new Set<string>();
  let match;
  while ((match = bracketPattern.exec(answer)) !== null) {
    const digits = match[0].match(/\d+/g) || [];
    for (const digit of digits) {
      if (!seenMarkers.has(digit)) {
        markers.push(digit);
        seenMarkers.add(digit);
      }
    }
  }
  const map = new Map<number, string>();
  markers.forEach((marker, index) => {
    map.set(index, marker);
  });
  return map;
}
export default function HomePage() {
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [loadingDocuments, setLoadingDocuments] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [asking, setAsking] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [listening, setListening] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [conversationId, setConversationId] = useState("");
  const [currentRequestId, setCurrentRequestId] = useState("");
  const [backendConnected, setBackendConnected] = useState<boolean | null>(null);
  const [clarificationRefine, setClarificationRefine] = useState("");
  const [activeCitation, setActiveCitation] = useState<number | null>(null);
  const citationRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const requestIdRef = useRef<string>("");
  const fileInput = useRef<HTMLInputElement>(null);
  const recognition = useRef<SpeechRecognitionLike | null>(null);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [dragging, setDragging] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<Record<string, number>>({});

  const refreshDocuments = useCallback(async () => {
    setLoadingDocuments(true);
    try {
      const items = await getDocuments();
      setDocuments(items);
      setSelectedIds((current) => current.filter((id) => items.some((doc) => doc.document_id === id)));
      setError("");
    } catch (err) {
      setError("Failed to load knowledge base. " + getUserFriendlyError(err));
      setBackendConnected(false);
    } finally {
      setLoadingDocuments(false);
    }
  }, []);

  useEffect(() => {
    setConversationId(window.crypto.randomUUID());
    void refreshDocuments();
  }, [refreshDocuments]);

  useEffect(() => {
    async function checkBackend() {
      try {
        await getDocuments();
        setBackendConnected(true);
      } catch {
        setBackendConnected(false);
      }
    }
    void checkBackend();

    return () => {
      if (recognition.current) {
        recognition.current.stop();
        recognition.current = null;
      }
      window.speechSynthesis?.cancel();
    };
  }, []);

  async function handleFiles(event: ChangeEvent<HTMLInputElement>) {
    const files = Array.from(event.target.files ?? []);
    if (!files.length) return;
    setUploading(true);
    setError("");
    try {
      for (const file of files) await uploadDocument(file);
      setNotice(`${files.length} document${files.length === 1 ? "" : "s"} indexed successfully.`);
      await refreshDocuments();
    } catch (err) {
      const errorMsg = getUserFriendlyError(err);
      if (errorMsg.includes("size") || errorMsg.includes("large")) {
        setError("File too large. Maximum size is 20 MB per file.");
      } else if (errorMsg.includes("format") || errorMsg.includes("type")) {
        setError("Invalid file format. Only PDF, DOCX, TXT, and CSV are supported.");
      } else {
        setError("Document upload failed. " + errorMsg);
      }
    } finally {
      setUploading(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  }



  function handleDragOver(e: React.DragEvent) {
    e.preventDefault();
    e.stopPropagation();
    setDragging(true);
  }

  function handleDragLeave(e: React.DragEvent) {
    e.preventDefault();
    e.stopPropagation();
    setDragging(false);
  }

  async function handleDrop(e: React.DragEvent) {
    e.preventDefault();
    e.stopPropagation();
    setDragging(false);

    const files = Array.from(e.dataTransfer.files);
    if (files.length === 0) return;

    // Validate files
    const validFiles = files.filter(f => {
      const ext = f.name.split('.').pop()?.toLowerCase();
      return ['pdf', 'docx', 'txt', 'csv'].includes(ext || '');
    });

    if (validFiles.length !== files.length) {
      setError('Some files were skipped. Only PDF, DOCX, TXT, and CSV are supported.');
    }

    if (validFiles.length > 0) {
      setSelectedFiles(validFiles);
    }
  }

  function removeSelectedFile(index: number) {
    setSelectedFiles(files => files.filter((_, i) => i !== index));
  }

  async function uploadSelectedFiles() {
    if (selectedFiles.length === 0) return;
    setUploading(true);
    setError('');
    setUploadProgress({});

    try {
      for (let i = 0; i < selectedFiles.length; i++) {
        const file = selectedFiles[i];
        setUploadProgress(prev => ({ ...prev, [file.name]: (i / selectedFiles.length) * 100 }));
        await uploadDocument(file);
        setUploadProgress(prev => ({ ...prev, [file.name]: 100 }));
      }
      setNotice(`${selectedFiles.length} document${selectedFiles.length === 1 ? '' : 's'} indexed successfully.`);
      setSelectedFiles([]);
      await refreshDocuments();
    } catch (err) {
      setError('Upload failed. ' + getUserFriendlyError(err));
    } finally {
      setUploading(false);
      setUploadProgress({});
    }
  }

  async function removeDocument(documentId: string) {
    try {
      await deleteDocument(documentId);
      setDocuments((current) => current.filter((doc) => doc.document_id !== documentId));
      setSelectedIds((current) => current.filter((id) => id !== documentId));
      setNotice("Document and its indexed chunks were deleted.");
    } catch (err) {
      setError("Failed to delete document. " + getUserFriendlyError(err));
    }
  }

  async function submitQuestion(event?: FormEvent, queryOverride?: string) {
    if (typeof event !== "undefined" && event !== null && "preventDefault" in event) {
      event.preventDefault();
    }
    const prompt = (queryOverride ?? question).trim();
    if (!prompt || asking) return;

    const requestId = window.crypto.randomUUID();
    requestIdRef.current = requestId;

    setAsking(true);
    setError("");
    setNotice("");
    const session = conversationId || window.crypto.randomUUID();
    setConversationId(session);
    try {
      const result = await askKnowledgeBase(prompt, session, selectedIds);

      if (requestId !== requestIdRef.current) {
        console.warn("Discarding late response from earlier request");
        return;
      }

      if (result.conversation_id) setConversationId(result.conversation_id);
      setTurns((current) => [...current, { question: prompt, result }]);
      setQuestion("");
    } catch (err) {
      if (requestId === requestIdRef.current) {
        setError(getUserFriendlyError(err));
      }
    } finally {
      if (requestId === requestIdRef.current) {
        setAsking(false);
      }
    }
  }

  async function submitClarification(event?: FormEvent) {
    event?.preventDefault();
    const refined = clarificationRefine.trim();
    if (!refined || asking) return;
    try {
      await submitQuestion(undefined, refined);
      setClarificationRefine("");
    } catch (err) {
      // Preserve clarification text on failure so user can retry
      setError(err instanceof Error ? err.message : "Failed to submit clarification.");
    }
  }

  function startVoiceInput() {
    if (recognition.current) {
      recognition.current.stop();
    }

    const speechWindow = window as SpeechWindow;
    const SpeechRecognitionConstructor = speechWindow.SpeechRecognition ?? speechWindow.webkitSpeechRecognition;

    if (!SpeechRecognitionConstructor) {
      setError("Speech recognition is not supported in this browser. Try Chrome or Edge.");
      return;
    }

    const instance = new SpeechRecognitionConstructor();
    instance.lang = "en-IN";
    instance.continuous = false;
    instance.interimResults = false;

    instance.onresult = (event) => {
      const transcript = Array.from(event.results).map((item) => item[0].transcript).join(" ").trim();
      if (transcript) {
        setQuestion((current) => current ? `${current} ${transcript}` : transcript);
      }
    };

    instance.onerror = (event) => {
      const errorMessages: Record<string, string> = {
        "no-speech": "No speech detected. Please try again.",
        "audio-capture": "Microphone not available. Please check permissions.",
        "not-allowed": "Microphone permission denied.",
        "network": "Network error during speech recognition.",
      };
      setError(errorMessages[event.error] || `Speech recognition error: ${event.error}`);
      setListening(false);
    };

    instance.onend = () => {
      setListening(false);
    };

    recognition.current = instance;
    setListening(true);

    try {
      instance.start();
    } catch (err) {
      setError("Failed to start speech recognition. Please try again.");
      setListening(false);
    }
  }

  function stopVoiceInput() {
    recognition.current?.stop();
    setListening(false);
  }

  function speakAnswer(text: string) {
    if (!("speechSynthesis" in window)) {
      setError("Text-to-speech is not supported in this browser.");
      return;
    }

    window.speechSynthesis.cancel();

    let cleanText = text
      .replace(/\[S\d+\]/g, "")
      .replace(/\*\*(.+?)\*\*/g, "$1")
      .replace(/\*(.+?)\*/g, "$1")
      .replace(/`(.+?)`/g, "$1")
      .replace(/^#+\s+/gm, "")
      .replace(/\n+/g, " ")
      .trim();

    if (!cleanText) {
      setError("No text to speak.");
      return;
    }

    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.lang = "en-IN";

    utterance.onstart = () => setSpeaking(true);
    utterance.onend = () => setSpeaking(false);
    utterance.onerror = (event) => {
      setSpeaking(false);
      setError(`Speech playback failed: ${event.error}`);
    };

    window.speechSynthesis.speak(utterance);
  }

  function stopSpeaking() {
    window.speechSynthesis.cancel();
    setSpeaking(false);
  }

  function startNewConversation() {
    stopSpeaking();
    requestIdRef.current = "";
    setConversationId(window.crypto.randomUUID());
    setTurns([]);
    setQuestion("");
    setClarificationRefine("");
    setError("");
    setNotice("Started a new conversation. Previous session memory is retained separately.");
  }

  return (
    <main className="app-shell">
      <header className="app-header">
        <div className="header-top">
          <div className="header-brand">
            <div className="brand-mark-large">KR</div>
            <div className="brand-title">
              <h1>Knowledge Retrieval Platform</h1>
              <span className="brand-subtitle">Multi-Agent RAG System ï¿½ M1 & M2</span>
            </div>
          </div>
          <div className="status-indicator">
            <span className={`status-dot ${backendConnected === null ? "status-dot-checking" : backendConnected ? "status-dot-active" : "status-dot-inactive"}`} />
            <span>{backendConnected === null ? "Checking..." : backendConnected ? "Backend Connected" : "Backend Unavailable"}</span>
          </div>
        </div>
      </header>

      <div className="workspace-grid">
        <aside className="panel knowledge-panel">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">KNOWLEDGE BASE</p>
              <h2>Documents</h2>
            </div>
            <span className="count-chip">{documents.length}</span>
          </div>
          <div className="upload-box">
            <div className="upload-symbol">
              <Upload size={20} />
            </div>
            <strong>{uploading ? "Indexing documents..." : "Add knowledge sources"}</strong>
            <span>PDF, DOCX, TXT and CSV ï¿½ up to 20 MB each</span>
            <button className="button button-primary" onClick={() => fileInput.current?.click()} disabled={uploading}>
              Choose files
            </button>
            <input ref={fileInput} type="file" accept={SUPPORTED_FORMATS} multiple hidden onChange={handleFiles} />
          </div>
          <div className="document-toolbar">
            <span>Indexed sources</span>
            <button className="text-button" onClick={() => void refreshDocuments()}>
              <RefreshCw size={12} /> Refresh
            </button>
          </div>
          <div className="document-list">
            {loadingDocuments ? (
              <p className="muted empty-state">Loading knowledge base...</p>
            ) : documents.length === 0 ? (
              <p className="muted empty-state">No documents yet. Upload your first source document.</p>
            ) : (
              documents.map((doc) => (
                <div className="document-row" key={doc.document_id}>
                  <input
                    aria-label={`Select ${doc.filename}`}
                    type="checkbox"
                    checked={selectedIds.includes(doc.document_id)}
                    onChange={(event) =>
                      setSelectedIds((current) =>
                        event.target.checked ? [...current, doc.document_id] : current.filter((id) => id !== doc.document_id)
                      )
                    }
                  />
                  <div className="file-type">{doc.file_type.toUpperCase()}</div>
                  <div className="document-info">
                    <strong title={doc.filename}>{doc.filename}</strong>
                    <span>{doc.chunk_count} chunks ï¿½ {formatBytes(doc.size_bytes)}</span>
                  </div>
                  <button
                    className="icon-button"
                    title="Delete document"
                    aria-label={`Delete ${doc.filename}`}
                    onClick={() => void removeDocument(doc.document_id)}
                  >
                    <X size={16} />
                  </button>
                </div>
              ))
            )}
          </div>
          <p className="selection-note">
            {selectedIds.length
              ? `${selectedIds.length} selected ? retrieval scoped to these documents`
              : "No selection ? searches all indexed documents"}
          </p>
        </aside>

        <section className="panel query-panel">
          <div className="panel-heading query-heading">
            <div>
              <p className="eyebrow">QUERY RESOLUTION</p>
              <h2>Knowledge assistant</h2>
            </div>
            <button className="text-button" onClick={startNewConversation}>
              New conversation <ExternalLink size={12} />
            </button>
          </div>
          <div className="conversation" aria-live="polite">
            {turns.length === 0 ? (
              <div className="welcome-state">
                <div className="welcome-icon">
                  <MessageCircle size={24} />
                </div>
                <h3>What do you need to know?</h3>
                <p>Ask a question about your uploaded documents. The system will retrieve evidence and cite the source chunks used.</p>
                <div className="example-queries">
                  <button onClick={() => setQuestion("Summarize the key points in the uploaded documents.")}>
                    Summarize my documents
                  </button>
                  <button onClick={() => setQuestion("What is the process described in the policy?")}>
                    Find a procedure
                  </button>
                </div>
              </div>
            ) : (
              turns.map((turn, index) => (
                <article className="turn" key={`${index}-${turn.result.conversation_id ?? "session"}`}>
                  <div className="user-question">
                    <span className="avatar user-avatar">Y</span>
                    <div>
                      <p className="message-label">YOU</p>
                      <p>{turn.question}</p>
                    </div>
                  </div>
                  {turn.result.clarification_required ? (
                    <div className="assistant-answer clarification-state">
                      <span className="avatar assistant-avatar">AI</span>
                      <div className="answer-content">
                        <div className="answer-topline">
                          <span className="grounding-tag clarification-required">Clarification needed</span>
                        </div>
                        <p className="clarification-prompt">{turn.result.answer}</p>
                        {index === turns.length - 1 ? (
                          <form className="clarification-form" onSubmit={submitClarification}>
                            <input
                              type="text"
                              value={clarificationRefine}
                              onChange={(e) => setClarificationRefine(e.target.value)}
                              placeholder="Provide more details..."
                              aria-label="Refine your question"
                              autoFocus
                            />
                            <button type="submit" className="button button-primary button-sm" disabled={asking || !clarificationRefine.trim()}>
                              {asking ? "Refining..." : "Refine query"}
                            </button>
                          </form>
                        ) : (
                          <p className="clarification-resolved">Clarification was provided in subsequent turn.</p>
                        )}
                      </div>
                    </div>
                  ) : turn.result.grounding_status === "insufficient_context" ? (
                    <div className="assistant-answer terminal-state">
                      <span className="avatar assistant-avatar">AI</span>
                      <div className="answer-content">
                        <div className="answer-topline">
                          <span className={`grounding-tag ${turn.result.grounding_status}`}>{groundingLabel(turn.result.grounding_status)}</span>
                          {turn.result.confidence && (
                            <span className={`confidence-tag confidence-${turn.result.confidence.toLowerCase()}`}>
                              {confidenceLabel(turn.result.confidence)}
                            </span>
                          )}
                        </div>
                        <p className="terminal-message">{turn.result.answer}</p>
                        {turn.result.citations.length > 0 && (
                          <div className="citations">
                            <div className="evidence-header">
                              <p className="message-label">SUPPORTING EVIDENCE</p>
                              <span className="evidence-count-badge">{turn.result.citations.length === 1 ? '1 source' : `${turn.result.citations.length} sources`}</span>
                            </div>
                            {turn.result.citations.map((source, citationIndex) => (
                              <div
                                className={`citation-card ${activeCitation === citationIndex ? "citation-active" : ""}`}
                                key={source.chunk_id}
                                ref={(el) => {
                                  if (el) citationRefs.current.set(citationIndex, el);
                                }}
                              >
                                <div className="citation-header">
                                  <span className="citation-marker">S{buildCitationMarkerMap(turn.result.answer).get(citationIndex) || (citationIndex + 1)}</span>
                                  <div className="citation-title-group">
                                    <strong className="citation-filename">{source.filename}</strong>
                                    {source.page_number && <span className="citation-page"> ï¿½ p.{source.page_number}</span>}
                                    {source.section && <span className="citation-section"> ï¿½ {source.section}</span>}
                                  </div>
                                </div>
                                <p className="citation-excerpt">{source.excerpt}</p>
                                <div className="citation-footer">
                                  <span className="chunk-id">Chunk: {source.chunk_id.slice(0, 8)}</span>
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                        <div className="retrieval-transparency">
                          <div className="transparency-header"><span className="transparency-title">Retrieval Pipeline</span><span className="transparency-subtitle">Evidence selection metrics</span></div>
                          <div className="transparency-grid">
                            <div className="metric-card">
                              <span className="metric-label">Retrieved</span>
                              <span className="metric-value">{turn.result.retrieval_metadata.candidate_count}</span><span className="metric-help">Initial candidates from vector search</span>
                            </div>
                            <div className="metric-card">
                              <span className="metric-label">Reranked</span>
                              <span className="metric-value">{turn.result.retrieval_metadata.reranked_count}</span><span className="metric-help">Retained after relevance ranking</span>
                            </div>
                            <div className="metric-card">
                              <span className="metric-label">Selected</span>
                              <span className="metric-value">{turn.result.retrieval_metadata.selected_count}</span><span className="metric-help">Supplied as generation context</span>
                            </div>
                          </div>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="assistant-answer">
                      <span className="avatar assistant-avatar">AI</span>
                      <div className="answer-content">
                        <div className="answer-topline">
                          <span className={`grounding-tag ${turn.result.grounding_status}`}>{groundingLabel(turn.result.grounding_status)}</span>
                          {turn.result.confidence && (
                            <span className={`confidence-tag confidence-${turn.result.confidence.toLowerCase()}`}>
                              {confidenceLabel(turn.result.confidence)}
                            </span>
                          )}
                          <button
                            className="text-button"
                            onClick={() => speaking ? stopSpeaking() : speakAnswer(turn.result.answer)}
                          >
                            {speaking ? (
                              <><MicOff size={12} /> Stop speaking</>
                            ) : (
                              <><Volume2 size={12} /> Speak answer</>
                            )}
                          </button>
                        </div>
                        {/* Query Understanding */}
                        {(turn.result.query_type || (typeof turn.result.query_classification_confidence === 'number' && isFinite(turn.result.query_classification_confidence))) && (
                          <div className="query-understanding">
                            <div className="query-understanding-header">
                              <span className="query-understanding-title">Query Understanding</span>
                            </div>
                            <div className="query-understanding-content">
                              {turn.result.query_type && (
                                <div className="query-info-item">
                                  <span className="query-info-label">Type:</span>
                                  <span className="query-info-value">{queryTypeLabel(turn.result.query_type)}</span>
                                </div>
                              )}
                              {typeof turn.result.query_classification_confidence === 'number' && isFinite(turn.result.query_classification_confidence) && (
                                <div className="query-info-item">
                                  <span className="query-info-label">Classification confidence:</span>
                                  <span className="query-info-value">{formatConfidencePercent(turn.result.query_classification_confidence)}</span>
                                </div>
                              )}
                            </div>
                          </div>
                        )}
                                                <AnswerRenderer
                          answer={turn.result.answer}
                          citations={turn.result.citations}
                          onCitationClick={(index) => {
                            setActiveCitation(index);
                            const element = citationRefs.current.get(index);
                            if (element) {
                              element.scrollIntoView({ behavior: "smooth", block: "center" });
                              element.classList.add("citation-highlight");
                              setTimeout(() => element.classList.remove("citation-highlight"), 2000);
                            }
                          }}
                        />
                        {turn.result.citations.length > 0 && (
                          <div className="citations">
                            <div className="evidence-header">
                              <p className="message-label">SUPPORTING EVIDENCE</p>
                              <span className="evidence-count-badge">{turn.result.citations.length === 1 ? '1 source' : `${turn.result.citations.length} sources`}</span>
                            </div>
                            {turn.result.citations.map((source, citationIndex) => (
                              <div
                                className={`citation-card ${activeCitation === citationIndex ? "citation-active" : ""}`}
                                key={source.chunk_id}
                                ref={(el) => {
                                  if (el) citationRefs.current.set(citationIndex, el);
                                }}
                              >
                                <div className="citation-header">
                                  <span className="citation-marker">S{buildCitationMarkerMap(turn.result.answer).get(citationIndex) || (citationIndex + 1)}</span>
                                  <div className="citation-title-group">
                                    <strong className="citation-filename">{source.filename}</strong>
                                    {source.page_number && <span className="citation-page"> ï¿½ p.{source.page_number}</span>}
                                    {source.section && <span className="citation-section"> ï¿½ {source.section}</span>}
                                  </div>
                                </div>
                                <p className="citation-excerpt">{source.excerpt}</p>
                                <div className="citation-footer">
                                  <span className="chunk-id">Chunk: {source.chunk_id.slice(0, 8)}</span>
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                        <div className="retrieval-transparency">
                          <div className="transparency-header"><span className="transparency-title">Retrieval Pipeline</span><span className="transparency-subtitle">Evidence selection metrics</span></div>
                          <div className="transparency-grid">
                            <div className="metric-card">
                              <span className="metric-label">Retrieved</span>
                              <span className="metric-value">{turn.result.retrieval_metadata.candidate_count}</span><span className="metric-help">Initial candidates from vector search</span>
                            </div>
                            <div className="metric-card">
                              <span className="metric-label">Reranked</span>
                              <span className="metric-value">{turn.result.retrieval_metadata.reranked_count}</span><span className="metric-help">Retained after relevance ranking</span>
                            </div>
                            <div className="metric-card">
                              <span className="metric-label">Selected</span>
                              <span className="metric-value">{turn.result.retrieval_metadata.selected_count}</span><span className="metric-help">Supplied as generation context</span>
                            </div>
                          </div>
                        </div>
                      </div>
                    </div>
                  )}
                </article>
              ))
            )}
            {asking && (
              <div className="thinking">
                <Loader2 className="loader" size={16} /> Understanding query, retrieving evidence and generating response...
              </div>
            )}
          </div>
          <form className="composer" onSubmit={submitQuestion}>
            <label className="sr-only" htmlFor="question">
              Ask a question
            </label>
            <textarea
              id="question"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  void submitQuestion();
                }
              }}
              placeholder="Ask a question about your knowledge base..."
              rows={3}
            />
            <div className="composer-footer">
              <div className="composer-hint">Enter to send ï¿½ Shift + Enter for a new line</div>
              <div className="composer-actions">
                <button
                  type="button"
                  className={`button button-secondary ${listening ? "listening" : ""}`}
                  onClick={listening ? stopVoiceInput : startVoiceInput}
                >
                  {listening ? <><MicOff size={14} /> Stop listening</> : <><Mic size={14} /> Voice input</>}
                </button>
                <button className="button button-primary" type="submit" disabled={asking || !question.trim()}>
                  {asking ? "Resolving..." : "Ask knowledge base"}
                </button>
              </div>
            </div>
          </form>
        </section>
      </div>

      {error && (
        <div className="notice notice-error" role="alert">
          {error}
          <button onClick={() => setError("")}>
            <X size={16} />
          </button>
        </div>
      )}
      {notice && (
        <div className="notice notice-success" role="status">
          {notice}
          <button onClick={() => setNotice("")}>
            <X size={16} />
          </button>
        </div>
      )}
      <footer className="footer">
        <span>Milestone 1 ï¿½ RAG ingestion ï¿½ Multi-agent query resolution ï¿½ Retrieval evaluation</span>
        <span>Speech recognition and synthesis use browser Web Speech APIs.</span>
      </footer>
    </main>
  );
}