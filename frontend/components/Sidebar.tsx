"use client";
import { useRef, useState } from "react";
import { Plus, Upload, RefreshCw, FileText, History, Trash2, LayoutDashboard, MessageCircle, Tag } from "lucide-react";
import ConversationItem from "./ConversationItem";
import type { KnowledgeDocument, ConversationListItem } from "@/lib/api";
import { getDocumentDomain, setDocumentDomain } from "@/lib/api";
export type WorkspaceView = "chat" | "documents" | "history" | "dashboard";
type Props = {
    view: WorkspaceView;
    onNavigate: (view: WorkspaceView) => void;
    documents: KnowledgeDocument[];
    selectedIds: string[];
    conversations: ConversationListItem[];
    activeId: string;
    busy: boolean;
    uploading: string | null;
    loadingDocuments: boolean;
    loadingHistory: boolean;
    search: string;
    onSearch: (value: string) => void;
    documentFilter: string | null;
    onDocumentFilter: (id: string | null) => void;
    onSelect: (id: string, checked: boolean) => void;
    onUpload: (files: File[]) => void;
    onDeleteDocument: (id: string) => void;
    onRefresh: () => void;
    onRefreshHistory: () => void;
    onNew: () => void;
    onOpen: (id: string) => void;
    onRename: (id: string, title: string) => Promise<void>;
    onDelete: (id: string) => Promise<void>;
    onSetDomain?: (id: string, domain: string | null) => Promise<void>;
};
const bytes = (n: number) => n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1048576).toFixed(1)} MB`;
function dayLabel(value: string) {
    const date = new Date(value), today = new Date(), yesterday = new Date();
    yesterday.setDate(today.getDate() - 1);
    if (date.toDateString() === today.toDateString())
        return "Today";
    if (date.toDateString() === yesterday.toDateString())
        return "Yesterday";
    return Number.isNaN(date.getTime()) ? "Date unavailable" : date.toLocaleDateString();
}
export function WorkspaceLibrary(p: Props) {
    const file = useRef<HTMLInputElement>(null);
    const [dragging, setDragging] = useState(false);
    const [editingDomain, setEditingDomain] = useState<string | null>(null);
    const [domainValues, setDomainValues] = useState<Record<string, string>>({});
    const groups = new Map<string, ConversationListItem[]>();
    for (const c of p.conversations) {
        const label = dayLabel(c.updated_at);
        groups.set(label, [...(groups.get(label) ?? []), c]);
    }

    const handleDomainChange = async (documentId: string, domain: string) => {
        try {
            await p.onSetDomain?.(documentId, domain || null);
            setDomainValues(prev => ({ ...prev, [documentId]: domain }));
            setEditingDomain(null);
        } catch (e) {
            console.error("Failed to set domain:", e);
        }
    };

    const startEditingDomain = (documentId: string, currentDomain: string | null) => {
        setDomainValues(prev => ({ ...prev, [documentId]: currentDomain || "" }));
        setEditingDomain(documentId);
    };
    if (p.view !== "documents" && p.view !== "history") return null;
    return <section className="sl-library-view" aria-label={p.view === "documents" ? "Documents library" : "Conversation history"}>
      <div className="sl-view-head"><div><h2>{p.view === "documents" ? "Documents" : "History"}</h2><p className="muted">{p.view === "documents" ? "Manage indexed sources and choose what to search." : "Search and reopen your saved conversations."}</p></div><button type="button" className="button button-secondary" onClick={() => p.onNavigate("chat")}>Back to chat</button></div>
      {p.view === "documents" ? <div className="sl-section-body">
        <div className={`sl-upload ${dragging ? "sl-dragging" : ""}`} onDragOver={e => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={e => { e.preventDefault(); setDragging(false); if (!p.busy && !p.uploading)
        p.onUpload(Array.from(e.dataTransfer.files)); }}>
          <input ref={file} type="file" hidden multiple accept=".pdf,.docx,.txt,.csv" onChange={e => { p.onUpload(Array.from(e.target.files ?? [])); e.target.value = ""; }}/>
          <button type="button" className="button sl-upload-button" disabled={p.busy || !!p.uploading} onClick={() => file.current?.click()}><Upload size={15}/> Upload documents</button>
          <small>PDF, DOCX, TXT, CSV · 20 MB each</small>
        </div>
        {p.uploading && <p className="sl-small" role="status">Indexing {p.uploading}…</p>}
        <div className="sl-row"><small>{p.documents.length} indexed sources</small><button type="button" className="text-button" onClick={p.onRefresh} disabled={p.busy || p.loadingDocuments || !!p.uploading}><RefreshCw size={13}/> Refresh</button></div>
        {p.loadingDocuments ? <p className="muted">Loading documents…</p> : !p.documents.length ? <p className="muted">No documents yet.</p> : p.documents.map(d => <div className={`sl-doc ${p.selectedIds.includes(d.document_id) ? "sl-active" : ""}`} key={d.document_id}>
          <div className="sl-row sl-doc-main"><input type="checkbox" aria-label={`Select ${d.filename}`} checked={p.selectedIds.includes(d.document_id)} disabled={p.busy} onChange={e => p.onSelect(d.document_id, e.target.checked)}/><FileText size={15}/><div className="sl-doc-info"><strong title={d.filename}>{d.filename}</strong><small>{d.file_type.toUpperCase()} · {d.chunk_count} chunks · {bytes(d.size_bytes)}</small>{d.created_at && <small>Uploaded {new Date(d.created_at).toLocaleDateString()}</small>}</div></div>
          <div className="sl-doc-meta">
            {editingDomain === d.document_id ? (
              <div className="sl-domain-edit">
                <select
                  value={domainValues[d.document_id] || ""}
                  onChange={(e) => setDomainValues(prev => ({ ...prev, [d.document_id]: e.target.value }))}
                  className="sl-domain-select"
                  autoFocus
                  onBlur={() => handleDomainChange(d.document_id, domainValues[d.document_id])}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") handleDomainChange(d.document_id, domainValues[d.document_id]);
                    if (e.key === "Escape") setEditingDomain(null);
                  }}
                >
                  <option value="">Unclassified</option>
                  <option value="HR">HR</option>
                  <option value="IT Support">IT Support</option>
                  <option value="Academic Administration">Academic Administration</option>
                  <option value="Finance">Finance</option>
                  <option value="Operations">Operations</option>
                </select>
              </div>
            ) : (
              <div className="sl-domain-display">
                {d.domain ? <span className="sl-domain-tag"><Tag size={12}/> {d.domain}</span> : <span className="muted sl-unclassified">Unclassified</span>}
                <button type="button" className="text-button" onClick={() => startEditingDomain(d.document_id, d.domain || null)} disabled={p.busy}>Edit</button>
              </div>
            )}
          </div>
          <div className="sl-doc-actions"><button type="button" className="text-button" disabled={p.busy} onClick={() => p.onDocumentFilter(d.document_id)}><History size={13}/> Related history</button><button type="button" className="icon-button" disabled={p.busy} title={`Delete ${d.filename}`} aria-label={`Delete ${d.filename}`} onClick={() => p.onDeleteDocument(d.document_id)}><Trash2 size={14}/></button></div>
        </div>)}
        <p className="selection-note">{p.selectedIds.length ? `${p.selectedIds.length} selected · scoped search` : "No selection · search all indexed documents"}</p>
      </div> : <div className="sl-section-body">
        <input className="sl-search" type="search" aria-label="Search history" placeholder="Search history" value={p.search} onChange={e => p.onSearch(e.target.value)}/>
        {p.documentFilter && <div className="sl-filter"><span>Related to {p.documents.find(d => d.document_id === p.documentFilter)?.filename ?? "selected document"}</span><button type="button" className="text-button" onClick={() => p.onDocumentFilter(null)}>Clear</button></div>}
        <div className="sl-row"><small>Saved conversations</small><button type="button" className="text-button" onClick={p.onRefreshHistory} disabled={p.busy || p.loadingHistory}>Refresh</button></div>
        {p.loadingHistory && <p className="muted">Loading history…</p>}
        {!p.loadingHistory && !p.conversations.length && <p className="muted">No matching conversations.</p>}
        {Array.from(groups, ([label, list]) => <div key={label}><p className="sl-date">{label}</p>{list.map(c => <ConversationItem key={c.conversation_id} conversation={c} isActive={c.conversation_id === p.activeId} disabled={p.busy} onClick={() => p.onOpen(c.conversation_id)} onRename={title => p.onRename(c.conversation_id, title)} onDelete={() => p.onDelete(c.conversation_id)}/>)}</div>)}
      </div>}
  </section>;
}

export default function Sidebar(p: Props) {
 const items = [{id:"chat", label:"Chat", Icon:MessageCircle}, {id:"documents", label:"Documents", Icon:FileText}, {id:"history",label:"History",Icon:History}, {id:"dashboard",label:"Dashboard",Icon:LayoutDashboard}] as const;
 return <aside className="sl-sidebar" aria-label="Workspace navigation">
  <button type="button" className="button button-primary sl-new" onClick={p.onNew} disabled={p.busy}><Plus size={16}/> New conversation</button>
  <nav className="sl-navigation" aria-label="Workspace sections">{items.map(({id,label,Icon}) => <button key={id} type="button" className={`sl-nav-item ${p.view === id ? "sl-active" : ""}`} aria-label={label} aria-current={p.view === id ? "page" : undefined} onClick={() => p.onNavigate(id)} disabled={p.busy}><Icon size={17}/><span>{label}</span>{id === "documents" && !p.loadingDocuments && <small>{p.documents.length}</small>}</button>)}</nav>
  <div className="sl-nav-scope"><small>{p.selectedIds.length ? `${p.selectedIds.length} selected · scoped search` : "Searching all indexed sources"}</small><button type="button" className="text-button" onClick={() => p.onNavigate("documents")} disabled={p.busy}>Manage sources</button></div>
 </aside>;
}