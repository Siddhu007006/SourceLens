"use client";
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type FormEvent,
} from "react";
import {
  PanelLeft,
  PanelRight,
  MessageCircle,
  Mic,
  X,
  Send,
  Eye,
} from "lucide-react";
import Sidebar, {
  WorkspaceLibrary,
  type WorkspaceView,
} from "../components/Sidebar";
import WorkspaceDashboard from "../components/WorkspaceDashboard";
import DockedEvidencePanel from "../components/DockedEvidencePanel";
import AnswerRenderer from "../components/AnswerRenderer";
import VoiceControlBar from "../components/VoiceControlBar";
import VoiceSettings from "../components/VoiceSettings";
import {
  answerConfidenceLabel,
  confidencePercent,
} from "@/lib/confidence-display";
import {
  askKnowledgeBase,
  deleteDocument,
  getDocuments,
  uploadDocument,
  getConversations,
  getConversationDetail,
  updateConversationTitle,
  deleteConversation,
  setDocumentDomain,
  type KnowledgeDocument,
  type QueryResult,
  type ConversationListItem,
  type ConversationDetail,
  type ConversationTurn,
} from "@/lib/api";
type Recognition = {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult:
    | ((e: {
        results: ArrayLike<{
          0: {
            transcript: string;
          };
          isFinal: boolean;
        }>;
      }) => void)
    | null;
  onerror: ((e: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
  abort?: () => void;
};
type SpeechWindow = Window & {
  SpeechRecognition?: new () => Recognition;
  webkitSpeechRecognition?: new () => Recognition;
};
const message = (e: unknown) =>
  e instanceof Error ? e.message : "Operation failed.";
const newId = () => window.crypto.randomUUID();
const grounding: Record<QueryResult["grounding_status"], string> = {
  supported: "Evidence supported",
  partially_supported: "Partially supported",
  unsupported: "Not fully verified",
  insufficient_context: "Insufficient evidence",
  clarification_required: "Clarification needed",
};
function roles(turn: ConversationTurn, id: string) {
  const r = turn.response,
    scope = r._request_document_scope;
  const result: string[] = [];
  if (scope?.document_ids?.includes(id) || scope?.document_id === id)
    result.push("Selected scope");
  if (r.transparency?.retrieved_chunks?.some((c) => c.document_id === id))
    result.push("Retrieved");
  if (r.transparency?.selected_chunks?.some((c) => c.document_id === id))
    result.push("Context");
  if (
    r.citations?.some((c) => c.document_id === id) ||
    r.transparency?.cited_chunks?.some((c) => c.document_id === id)
  )
    result.push("Cited");
  return result;
}
export default function HomePage() {
  const [view, setView] = useState<WorkspaceView>("chat");
  const [historyAvailable, setHistoryAvailable] = useState(false);
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]),
    [selectedIds, setSelectedIds] = useState<string[]>([]),
    [question, setQuestion] = useState(""),
    [turns, setTurns] = useState<ConversationTurn[]>([]);
  const [conversations, setConversations] = useState<ConversationListItem[]>(
      [],
    ),
    [details, setDetails] = useState<Record<string, ConversationDetail>>({}),
    [searchingHistory, setSearchingHistory] = useState(false),
    [activeId, setActiveId] = useState(""),
    [search, setSearch] = useState(""),
    [docFilter, setDocFilter] = useState<string | null>(null);
  const [loadingDocs, setLoadingDocs] = useState(true),
    [loadingHistory, setLoadingHistory] = useState(true),
    [uploading, setUploading] = useState<string | null>(null),
    [busy, setBusy] = useState(false),
    [connected, setConnected] = useState<boolean | null>(null),
    [error, setError] = useState(""),
    [notice, setNotice] = useState(""),
    [scopeWarning, setScopeWarning] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true),
    [mobileSidebar, setMobileSidebar] = useState(false),
    [evidenceOpen, setEvidenceOpen] = useState(false),
    [evidenceIndex, setEvidenceIndex] = useState<number | null>(null),
    [chunkId, setChunkId] = useState<string | null>(null),
    [selectionVersion, setSelectionVersion] = useState(0);
  const [lang, setLang] = useState("en-IN"),
    [voice, setVoice] = useState<SpeechSynthesisVoice | null>(null),
    [listening, setListening] = useState(false),
    [playback, setPlayback] = useState<{
      index: number;
      paused: boolean;
    } | null>(null);
  const lock = useRef(false),
    recognition = useRef<Recognition | null>(null),
    speech = useRef<SpeechSynthesisUtterance | null>(null),
    textarea = useRef<HTMLTextAreaElement>(null),
    scroll = useRef<HTMLDivElement>(null),
    historySeq = useRef(0);
  const refreshDocuments = useCallback(async () => {
    setLoadingDocs(true);
    try {
      const docs = await getDocuments();
      setDocuments(docs);
      setConnected(true);
      return docs;
    } catch (e) {
      setConnected(false);
      setError(message(e));
      return null;
    } finally {
      setLoadingDocs(false);
    }
  }, []);
  const refreshHistory = useCallback(async () => {
    const seq = ++historySeq.current;
    setLoadingHistory(true);
    try {
      const all: ConversationListItem[] = [];
      for (let offset = 0; ; offset += 100) {
        const page = await getConversations(100, offset);
        all.push(...page);
        if (page.length < 100) break;
      }
      if (seq !== historySeq.current) return;
      setConversations(all);
      setHistoryAvailable(true);
      setDetails({});
    } catch (e) {
      if (seq === historySeq.current) {
        setHistoryAvailable(false);
        setError(`History: ${message(e)}`);
      }
    } finally {
      if (seq === historySeq.current) setLoadingHistory(false);
    }
  }, []);
  useEffect(() => {
    setActiveId(newId());
    void refreshDocuments();
    void refreshHistory();
    return () => {
      const r = recognition.current;
      recognition.current = null;
      r?.abort?.();
      if (r && !r.abort) r.stop();
      speech.current = null;
      window.speechSynthesis?.cancel();
    };
  }, [refreshDocuments, refreshHistory]);
  // Full-text search and document associations use saved response snapshots, never inferred usage.
  useEffect(() => {
    if (!search.trim() && !docFilter && view !== "dashboard") {
      setSearchingHistory(false);
      return;
    }
    let cancelled = false;
    setSearchingHistory(true);
    const timer = window.setTimeout(async () => {
      const next: Record<string, ConversationDetail> = {};
      let failed = false;
      for (let i = 0; i < conversations.length; i += 6) {
        const batch = await Promise.allSettled(
          conversations
            .slice(i, i + 6)
            .map((c) => getConversationDetail(c.conversation_id)),
        );
        if (cancelled) return;
        for (const result of batch) {
          if (result.status === "fulfilled")
            next[result.value.conversation_id] = result.value;
          else failed = true;
        }
      }
      if (!cancelled) {
        setDetails(next);
        setSearchingHistory(false);
        if (failed)
          setError(
            "Some historical conversations could not be loaded; search results may be incomplete.",
          );
      }
    }, 200);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [search, docFilter, conversations, view]);
  useEffect(() => {
    if (textarea.current) {
      textarea.current.style.height = "44px";
      textarea.current.style.height = `${Math.min(200, Math.max(44, textarea.current.scrollHeight))}px`;
    }
  }, [question, view]);
  useEffect(() => {
    if (scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight;
  }, [turns, busy, view]);
  function begin() {
    if (lock.current) return false;
    lock.current = true;
    setBusy(true);
    setError("");
    setNotice("");
    return true;
  }
  function end() {
    lock.current = false;
    setBusy(false);
  }
  function stopInput() {
    const r = recognition.current;
    recognition.current = null;
    if (r) {
      r.onresult = null;
      r.onerror = null;
      r.onend = null;
      try {
        r.stop();
      } catch {}
    }
    setListening(false);
  }
  function stopSpeaking() {
    speech.current = null;
    window.speechSynthesis?.cancel();
    setPlayback(null);
  }
  function resetEvidence() {
    setEvidenceIndex(null);
    setEvidenceOpen(false);
    setChunkId(null);
  }
  function openEvidence(index: number, id?: string) {
    setEvidenceIndex(index);
    setChunkId(id ?? null);
    setSelectionVersion((v) => v + 1);
    setEvidenceOpen(true);
  }
  function navigate(next: WorkspaceView) {
    if (lock.current) return;
    if (next !== "chat") {
      stopInput();
      stopSpeaking();
    }
    setView(next);
    setMobileSidebar(false);
  }
  function newConversation() {
    if (lock.current) return;
    stopInput();
    stopSpeaking();
    setView("chat");
    setActiveId(newId());
    setTurns([]);
    setQuestion("");
    setSelectedIds((old) =>
      old.filter((id) => documents.some((d) => d.document_id === id)),
    );
    setScopeWarning(false);
    setError("");
    setNotice("");
    resetEvidence();
    setMobileSidebar(false);
  }
  async function loadConversation(id: string) {
    if (!begin()) return;
    stopInput();
    stopSpeaking();
    try {
      const detail = await getConversationDetail(id);
      setView("chat");
      setActiveId(detail.conversation_id);
      setTurns(detail.turns);
      setQuestion("");
      const last = detail.turns.at(-1);
      const scope = last?.response._request_document_scope;
      const ids = scope?.document_ids?.length
        ? scope.document_ids
        : scope?.document_id
          ? [scope.document_id]
          : [];
      const valid = ids.filter((x) =>
        documents.some((d) => d.document_id === x),
      );
      setSelectedIds(valid);
      setScopeWarning(!scope || valid.length !== ids.length);
      resetEvidence();
      const related = docFilter
        ? detail.turns.findIndex((t) => roles(t, docFilter).length > 0)
        : -1;
      const index =
        related >= 0 && !detail.turns[related].response.clarification_required
          ? related
          : detail.turns.reduce(
              (last, t, i) => (t.response.clarification_required ? last : i),
              -1,
            );
      if (index >= 0) {
        openEvidence(index);
        if (related >= 0)
          window.setTimeout(
            () =>
              document
                .getElementById(`turn-${detail.turns[index].turn_index}`)
                ?.scrollIntoView({ block: "start" }),
            100,
          );
      }
      setMobileSidebar(false);
      setDetails((old) => ({ ...old, [id]: detail }));
    } catch (e) {
      setError(message(e));
    } finally {
      end();
    }
  }
  async function rename(id: string, title: string) {
    if (!begin()) throw new Error("Another operation is active.");
    try {
      await updateConversationTitle(id, title);
      await refreshHistory();
    } finally {
      end();
    }
  }
  async function removeConversation(id: string) {
    if (!begin()) throw new Error("Another operation is active.");
    try {
      await deleteConversation(id);
      if (id === activeId) {
        stopInput();
        stopSpeaking();
        setActiveId(newId());
        setTurns([]);
        setQuestion("");
        setScopeWarning(false);
        resetEvidence();
      }
      await refreshHistory();
    } finally {
      end();
    }
  }
  async function upload(files: File[]) {
    if (!files.length || !begin()) return;
    try {
      const errors: string[] = [];
      let completed = 0;
      for (const file of files) {
        if (
          !/\.(pdf|docx|txt|csv)$/i.test(file.name) ||
          !file.size ||
          file.size > 20 * 1024 * 1024
        ) {
          errors.push(
            `${file.name}: unsupported format, empty, or exceeds 20 MB.`,
          );
          continue;
        }
        setUploading(file.name);
        try {
          await uploadDocument(file);
          completed++;
        } catch (e) {
          errors.push(`${file.name}: ${message(e)}`);
        }
      }
      await refreshDocuments();
      if (completed) setNotice(`${completed} document(s) indexed.`);
      if (errors.length) setError(errors.join("\n"));
    } finally {
      setUploading(null);
      end();
    }
  }
  async function removeDocument(id: string) {
    if (lock.current) return;
    if (!begin()) return;
    try {
      await deleteDocument(id);
      if (selectedIds.includes(id)) {
        setSelectedIds((old) => old.filter((x) => x !== id));
        setScopeWarning(true);
      }
      await refreshDocuments();
      await refreshHistory();
      if (docFilter === id) setDocFilter(null);
      setNotice("Document deleted successfully");
    } catch (e) {
      setError(message(e));
    } finally {
      end();
    }
  }
  async function handleSetDomain(id: string, domain: string | null) {
    try {
      await setDocumentDomain(id, domain);
      await refreshDocuments();
      setNotice(
        `Domain ${domain ? "set to " + domain : "removed"} successfully`,
      );
    } catch (e) {
      setError(message(e));
    }
  }
  async function submit(e?: FormEvent) {
    e?.preventDefault();
    const prompt = question.trim();
    if (!prompt || scopeWarning) return;
    if (
      selectedIds.some((id) => !documents.some((d) => d.document_id === id))
    ) {
      setSelectedIds((old) =>
        old.filter((id) => documents.some((d) => d.document_id === id)),
      );
      setScopeWarning(true);
      return;
    }
    if (!begin()) return;
    stopInput();
    const id = activeId || newId(),
      scope = [...selectedIds];
    setActiveId(id);
    try {
      const result = await askKnowledgeBase(prompt, id, scope, true);
      setActiveId(result.conversation_id || id);
      const entry: ConversationTurn = {
        turn_index: (turns.at(-1)?.turn_index ?? -1) + 1,
        question: prompt,
        response: {
          ...result,
          _request_document_scope: { document_ids: scope, document_id: null },
        },
      };
      setTurns((old) => [...old, entry]);
      setQuestion("");
      if (!result.clarification_required) openEvidence(turns.length);
      await refreshHistory();
    } catch (e) {
      setError(message(e));
    } finally {
      end();
    }
  }
  function startInput() {
    stopInput();
    const w = window as SpeechWindow,
      C = w.SpeechRecognition ?? w.webkitSpeechRecognition;
    if (!C) {
      setError("Speech recognition is not supported in this browser.");
      return;
    }
    const r = new C();
    recognition.current = r;
    r.lang = lang;
    r.continuous = false;
    r.interimResults = false;
    r.onresult = (e) => {
      if (recognition.current !== r) return;
      const text = Array.from(e.results)
        .filter((x) => x.isFinal)
        .map((x) => x[0].transcript)
        .join(" ")
        .trim();
      if (text) setQuestion((old) => `${old}${old ? " " : ""}${text}`);
    };
    r.onerror = (e) => {
      if (recognition.current !== r) return;
      setError(`Speech recognition: ${e.error}`);
      setListening(false);
    };
    r.onend = () => {
      if (recognition.current === r) {
        recognition.current = null;
        setListening(false);
      }
    };
    try {
      r.start();
      setListening(true);
    } catch (e) {
      recognition.current = null;
      setError(message(e));
      setListening(false);
    }
  }
  function play(index: number, text: string) {
    const s = window.speechSynthesis;
    if (!s) {
      setError("Speech playback is unavailable.");
      return;
    }
    if (playback?.index === index && playback.paused && speech.current) {
      s.resume();
      setPlayback({ index, paused: false });
      return;
    }
    stopSpeaking();
    const clean = text
      .replace(/\[S\d+(?:\s*,\s*S\d+)*\]/g, "")
      .replace(/[*`#]/g, "")
      .trim();
    if (!clean) return;
    const u = new SpeechSynthesisUtterance(clean);
    u.lang = voice?.lang || lang;
    if (voice) u.voice = voice;
    speech.current = u;
    u.onend = () => {
      if (speech.current === u) {
        speech.current = null;
        setPlayback(null);
      }
    };
    u.onerror = (e) => {
      if (speech.current === u) {
        speech.current = null;
        setPlayback(null);
        setError(`Speech playback: ${e.error}`);
      }
    };
    try {
      setPlayback({ index, paused: false });
      s.speak(u);
    } catch (e) {
      speech.current = null;
      setPlayback(null);
      setError(message(e));
    }
  }
  function pause(index: number) {
    if (playback?.index !== index || !speech.current) return;
    window.speechSynthesis.pause();
    setPlayback({ index, paused: true });
  }
  const filtered = conversations.filter((c) => {
    const d = details[c.conversation_id];
    const matchesDocument =
      !docFilter || d?.turns.some((t) => roles(t, docFilter).length > 0);
    const q = search.trim().toLowerCase();
    const matchesSearch =
      !q ||
      `${c.title ?? ""} ${c.first_query_preview ?? ""}`
        .toLowerCase()
        .includes(q) ||
      d?.turns.some(
        (t) =>
          t.question.toLowerCase().includes(q) ||
          t.response.answer.toLowerCase().includes(q),
      );
    return matchesDocument && matchesSearch;
  });
  const searching = searchingHistory;
  const pending = turns.at(-1)?.response.clarification_required;
  const activeEvidence =
    evidenceIndex === null ? null : (turns[evidenceIndex]?.response ?? null);
  const lastEvidenceIndex = turns.reduce(
    (last, t, i) => (t.response.clarification_required ? last : i),
    -1,
  );
  const evidenceResponses = turns.flatMap((t, index) =>
    t.response.clarification_required ? [] : [{ index, question: t.question }],
  );
  const hasEvidence =
    (activeEvidence !== null && !activeEvidence.clarification_required) ||
    lastEvidenceIndex >= 0;
  function toggleEvidence() {
    if (!hasEvidence) return;
    if (evidenceOpen) setEvidenceOpen(false);
    else if (activeEvidence && !activeEvidence.clarification_required)
      setEvidenceOpen(true);
    else openEvidence(lastEvidenceIndex);
    setMobileSidebar(false);
  }
  return (
    <main className="app-shell sl-app">
      <header className="app-header">
        <div className="header-top">
          <div className="header-brand">
            <button
              type="button"
              className="icon-button sl-desktop-toggle"
              aria-label="Toggle sidebar"
              aria-expanded={sidebarOpen}
              onClick={() => setSidebarOpen((v) => !v)}
            >
              <PanelLeft size={20} />
            </button>
            <button
              type="button"
              className="icon-button sl-mobile-toggle"
              aria-label="Toggle sidebar"
              aria-expanded={mobileSidebar}
              onClick={() => {
                setMobileSidebar((v) => !v);
                setEvidenceOpen(false);
              }}
            >
              <PanelLeft size={20} />
            </button>
            <div className="brand-mark-large">
              <svg width="20" height="20" viewBox="0 0 20 20" fill="none">
                <circle
                  cx="8"
                  cy="8"
                  r="5.5"
                  stroke="currentColor"
                  strokeWidth="2"
                />
                <path
                  d="M12 12l6 6"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                />
              </svg>
            </div>
            <div className="brand-title">
              <h1>SourceLens</h1>
              <span className="brand-subtitle">Ask. Explore. Understand.</span>
            </div>
          </div>
          <div className="sl-row">
            <div className="status-indicator">
              <span
                className={`status-dot ${connected === null ? "status-dot-checking" : connected ? "status-dot-active" : "status-dot-inactive"}`}
              />
              {connected === null
                ? "Checking…"
                : connected
                  ? "Connected"
                  : "Disconnected"}
            </div>
            {view === "chat" && (
              <button
                type="button"
                className="text-button sl-evidence-toggle"
                aria-label="Toggle evidence panel"
                title={evidenceOpen ? "Hide evidence" : "Show evidence"}
                disabled={!hasEvidence}
                aria-expanded={evidenceOpen}
                onClick={toggleEvidence}
              >
                <PanelRight size={18} />
                <span>Evidence</span>
              </button>
            )}
          </div>
        </div>
      </header>
      <div
        className={`sl-workspace ${sidebarOpen ? "" : "sl-sidebar-collapsed"} ${mobileSidebar ? "sl-mobile-sidebar-open" : ""}`}
      >
        {mobileSidebar && (
          <button
            type="button"
            className="sl-sidebar-backdrop"
            aria-label="Close sidebar"
            onClick={() => setMobileSidebar(false)}
          />
        )}
        <Sidebar
          view={view}
          onNavigate={navigate}
          documents={documents}
          selectedIds={selectedIds}
          conversations={filtered}
          activeId={activeId}
          busy={busy}
          uploading={uploading}
          loadingDocuments={loadingDocs}
          loadingHistory={loadingHistory || searching}
          search={search}
          onSearch={setSearch}
          documentFilter={docFilter}
          onDocumentFilter={(id) => {
            setDocFilter(id);
            if (id) navigate("history");
          }}
          onSelect={(id, checked) => {
            setSelectedIds((old) =>
              checked
                ? [...new Set([...old, id])]
                : old.filter((x) => x !== id),
            );
          }}
          onUpload={(files) => void upload(files)}
          onDeleteDocument={(id) => void removeDocument(id)}
          onRefresh={() => void refreshDocuments()}
          onRefreshHistory={() => void refreshHistory()}
          onNew={newConversation}
          onOpen={(id) => void loadConversation(id)}
          onRename={rename}
          onDelete={removeConversation}
          onSetDomain={handleSetDomain}
        />
        {view === "documents" || view === "history" ? (
          <WorkspaceLibrary
            view={view}
            onNavigate={navigate}
            documents={documents}
            selectedIds={selectedIds}
            conversations={filtered}
            activeId={activeId}
            busy={busy}
            uploading={uploading}
            loadingDocuments={loadingDocs}
            loadingHistory={loadingHistory || searching}
            search={search}
            onSearch={setSearch}
            documentFilter={docFilter}
            onDocumentFilter={(id) => {
              setDocFilter(id);
              if (id) navigate("history");
            }}
            onSelect={(id, checked) => {
              setSelectedIds((old) =>
                checked
                  ? [...new Set([...old, id])]
                  : old.filter((x) => x !== id),
              );
            }}
            onUpload={(files) => void upload(files)}
            onDeleteDocument={(id) => void removeDocument(id)}
            onRefresh={() => void refreshDocuments()}
            onRefreshHistory={() => void refreshHistory()}
            onNew={newConversation}
            onOpen={(id) => void loadConversation(id)}
            onRename={rename}
            onDelete={removeConversation}
            onSetDomain={handleSetDomain}
          />
        ) : view === "dashboard" ? (
          <WorkspaceDashboard
            documents={documents}
            conversations={conversations}
            details={details}
            historyAvailable={historyAvailable}
            loading={loadingHistory || searchingHistory}
            loadingDocuments={loadingDocs}
            connected={connected}
            onRefresh={() => {
              void refreshDocuments();
              void refreshHistory();
            }}
            onOpen={(id) => void loadConversation(id)}
          />
        ) : (
          <>
            <section className="query-panel sl-main" aria-label="Conversation">
              <div className="sl-conversation-heading">
                <strong>
                  {conversations.find((c) => c.conversation_id === activeId)
                    ?.title || "New conversation"}
                </strong>
                <small>
                  {selectedIds.length
                    ? `${selectedIds.length} scoped sources`
                    : "All indexed sources"}
                </small>
              </div>
              <div className="conversation" ref={scroll} aria-live="polite">
                {!turns.length ? (
                  <div className="welcome-state">
                    <div className="welcome-icon">
                      <MessageCircle size={25} />
                    </div>
                    <h3>What would you like to know?</h3>
                    <p>
                      Ask about your sources and inspect the evidence behind
                      each answer.
                    </p>
                    <div className="example-queries">
                      <button
                        type="button"
                        onClick={() =>
                          setQuestion(
                            "Summarize the key points in the uploaded documents.",
                          )
                        }
                      >
                        Summarize my documents
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          setQuestion(
                            "What process is described in the sources?",
                          )
                        }
                      >
                        Find a procedure
                      </button>
                    </div>
                  </div>
                ) : (
                  turns.map((t, i) => (
                    <article
                      className={`turn${evidenceOpen && evidenceIndex === i ? " sl-turn-evidence-active" : ""}`}
                      id={`turn-${t.turn_index}`}
                      key={`${activeId}-${t.turn_index}`}
                    >
                      <div className="user-question">
                        <span className="avatar user-avatar">Y</span>
                        <div className="answer-content">
                          <p className="message-label">YOU</p>
                          <p className="sl-question-text">{t.question}</p>
                          {t.created_at && (
                            <small className="sl-small">
                              {new Date(t.created_at).toLocaleString()}
                            </small>
                          )}
                          {docFilter && roles(t, docFilter).length > 0 && (
                            <small className="sl-small">
                              {roles(t, docFilter).join(" · ")}
                            </small>
                          )}
                        </div>
                      </div>
                      <div className="assistant-answer">
                        <span className="avatar assistant-avatar">AI</span>
                        <div className="answer-content">
                          <div className="answer-topline">
                            <span
                              className={`grounding-tag ${t.response.grounding_status}`}
                            >
                              {grounding[t.response.grounding_status] ??
                                t.response.grounding_status}
                            </span>
                            {!t.response.clarification_required && (
                              <span
                                className={`confidence-tag confidence-${t.response.confidence?.toLowerCase()}`}
                              >
                                {answerConfidenceLabel(t.response)} answer
                                confidence
                              </span>
                            )}
                            {confidencePercent(
                              t.response.query_classification_confidence,
                            ) !== null && (
                              <span
                                className="sl-classification-confidence"
                                title="Confidence in the query classification, not the correctness of the answer"
                              >
                                Classification{" "}
                                {confidencePercent(
                                  t.response.query_classification_confidence,
                                )}
                              </span>
                            )}
                          </div>
                          <AnswerRenderer
                            answer={t.response.answer}
                            citations={t.response.citations ?? []}
                            transparency={t.response.transparency}
                            onCitationClick={(index) =>
                              openEvidence(
                                i,
                                t.response.citations?.[index]?.chunk_id,
                              )
                            }
                          />
                          {t.response.clarification_required ? (
                            i === turns.length - 1 ? (
                              <p className="sl-small">
                                Reply in the composer below to refine your
                                question.
                              </p>
                            ) : null
                          ) : (
                            <div className="sl-answer-actions">
                              <button
                                type="button"
                                className={`text-button${evidenceOpen && evidenceIndex === i ? " sl-selected-evidence-action" : ""}`}
                                aria-pressed={
                                  evidenceOpen && evidenceIndex === i
                                }
                                title={`View evidence for response ${i + 1}`}
                                onClick={() => openEvidence(i)}
                              >
                                <Eye size={15} /> View evidence
                              </button>
                              <VoiceControlBar
                                isPlaying={playback?.index === i}
                                isPaused={
                                  playback?.index === i && playback.paused
                                }
                                onPlay={() => play(i, t.response.answer)}
                                onPause={() => pause(i)}
                                onStop={stopSpeaking}
                              />
                            </div>
                          )}
                        </div>
                      </div>
                    </article>
                  ))
                )}
                {busy && (
                  <div className="thinking" role="status">
                    <span className="loader" /> Working…
                  </div>
                )}
              </div>
              {scopeWarning && (
                <div className="sl-scope-warning" role="alert">
                  Previous document scope is unavailable or contains deleted
                  sources. Confirm the current selection before asking again.
                  <button
                    type="button"
                    className="text-button"
                    onClick={() => setScopeWarning(false)}
                  >
                    Use current scope
                  </button>
                </div>
              )}
              <form
                className={`composer ${pending ? "clarification-form" : ""}`}
                onSubmit={submit}
              >
                <div className="composer-inner">
                  <label className="sr-only" htmlFor="question">
                    {pending ? "Refine your question" : "Ask a question"}
                  </label>
                  <textarea
                    ref={textarea}
                    id="question"
                    disabled={busy}
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                    onKeyDown={(e) => {
                      if (
                        e.key === "Enter" &&
                        !e.shiftKey &&
                        !e.nativeEvent.isComposing
                      ) {
                        e.preventDefault();
                        void submit();
                      }
                    }}
                    placeholder={
                      pending
                        ? "Provide clarification…"
                        : "Ask about your sources…"
                    }
                    rows={1}
                  />
                  <div className="composer-footer">
                    <span className="composer-hint">
                      Enter to send · Shift + Enter for a new line
                    </span>
                    <div className="composer-actions">
                      <button
                        type="button"
                        className={`button button-secondary ${listening ? "listening" : ""}`}
                        disabled={busy}
                        onClick={listening ? stopInput : startInput}
                      >
                        <Mic size={15} />
                        {listening ? "Stop listening" : "Voice input"}
                      </button>
                      <VoiceSettings
                        onLanguageChange={setLang}
                        onVoiceChange={setVoice}
                      />
                      <button
                        type="submit"
                        className="button button-primary"
                        disabled={busy || scopeWarning || !question.trim()}
                      >
                        <Send size={14} />
                        {pending ? "Refine query" : "Ask"}
                      </button>
                    </div>
                  </div>
                </div>
              </form>
            </section>
            {!evidenceOpen && hasEvidence && (
              <button
                type="button"
                className="sl-evidence-rail"
                aria-label="Reopen evidence panel"
                title="Reopen evidence panel"
                onClick={toggleEvidence}
              >
                <PanelRight size={18} />
                <span>Evidence</span>
              </button>
            )}
            <DockedEvidencePanel
              result={activeEvidence}
              isOpen={evidenceOpen}
              onClose={() => setEvidenceOpen(false)}
              selectedChunkId={chunkId}
              selectionVersion={selectionVersion}
              turnLabel={
                evidenceIndex === null ? "" : `Response ${evidenceIndex + 1}`
              }
              responses={evidenceResponses}
              activeIndex={evidenceIndex}
              onSelectResponse={(index) => {
                openEvidence(index);
                const turn = turns[index];
                if (turn)
                  window.requestAnimationFrame(() =>
                    document
                      .getElementById(`turn-${turn.turn_index}`)
                      ?.scrollIntoView({ block: "start", behavior: "auto" }),
                  );
              }}
            />
          </>
        )}
      </div>
      {(error || notice) && (
        <div
          className={`notice ${error ? "notice-error" : "notice-success"}`}
          role={error ? "alert" : "status"}
        >
          {error || notice}
          <button
            type="button"
            aria-label="Dismiss message"
            onClick={() => {
              setError("");
              setNotice("");
            }}
          >
            <X size={16} />
          </button>
        </div>
      )}
    </main>
  );
}