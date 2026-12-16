"use client";
import { useState } from "react";
import { Edit2, Trash2 } from "lucide-react";
import type { ConversationListItem } from "@/lib/api";
export default function ConversationItem({ conversation: c, isActive, disabled, onClick, onRename, onDelete }: {
    conversation: ConversationListItem;
    isActive: boolean;
    disabled?: boolean;
    onClick: () => void;
    onRename: (title: string) => Promise<void>;
    onDelete: () => Promise<void>;
}) {
    const [editing, setEditing] = useState(false), [title, setTitle] = useState(""), [pending, setPending] = useState(false), [error, setError] = useState("");
    const display = c.title || c.first_query_preview || "Untitled conversation";
    async function rename() { if (!title.trim() || pending)
        return; setPending(true); setError(""); try {
        await onRename(title.trim());
        setEditing(false);
    }
    catch (e) {
        setError(e instanceof Error ? e.message : "Rename failed");
    }
    finally {
        setPending(false);
    } }
    async function remove() { if (!window.confirm(`Delete conversation “${display}”?`))
        return; setPending(true); setError(""); try {
        await onDelete();
    }
    catch (e) {
        setError(e instanceof Error ? e.message : "Delete failed");
    }
    finally {
        setPending(false);
    } }
    return <div className={`sl-history-item ${isActive ? "sl-active" : ""}`}>
 {editing ? <form className="sl-rename" onSubmit={e => { e.preventDefault(); void rename(); }}><input aria-label="Conversation title" value={title} maxLength={200} onChange={e => setTitle(e.target.value)} onKeyDown={e => { if (e.key === "Escape")
        setEditing(false); }} autoFocus/><button className="text-button" disabled={pending || disabled || !title.trim()} type="submit">Save</button><button className="text-button" type="button" onClick={() => setEditing(false)}>Cancel</button></form> : <div className="sl-row"><button type="button" className="sl-history-open" title={display} aria-current={isActive ? "page" : undefined} disabled={disabled || pending} onClick={onClick}><strong>{display}</strong><small>{new Date(c.updated_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })} · {c.message_count} messages</small></button><button type="button" className="icon-button" aria-label={`Rename ${display}`} disabled={disabled || pending} onClick={() => { setTitle(display); setEditing(true); }}><Edit2 size={13}/></button><button type="button" className="icon-button" aria-label={`Delete conversation ${display}`} disabled={disabled || pending} onClick={() => void remove()}><Trash2 size={13}/></button></div>}
 {error && <p role="alert" className="sl-small">{error}</p>}</div>;
}