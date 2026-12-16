"use client";
import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { answerConfidenceLabel, confidencePercent } from "@/lib/confidence-display";
import type { QueryResult, ChunkTransparency } from "@/lib/api";
const stages = [["cited_chunks", "Cited"], ["selected_chunks", "Context"], ["reranked_chunks", "Reranked"], ["retrieved_chunks", "Retrieved"]] as const;
type Stage = typeof stages[number][0];
export default function DockedEvidencePanel({ result, isOpen, onClose, selectedChunkId, selectionVersion = 0, turnLabel, responses = [], activeIndex = null, onSelectResponse }: {
    result: QueryResult | null;
    isOpen: boolean;
    onClose: () => void;
    selectedChunkId: string | null;
    selectionVersion?: number;
    turnLabel: string;
    responses?: { index: number; question: string }[];
    activeIndex?: number | null;
    onSelectResponse?: (index: number) => void;
}) {
    const [width, setWidth] = useState(380), [stage, setStage] = useState<Stage>("cited_chunks"), [expanded, setExpanded] = useState<string[]>([]);
    const panel = useRef<HTMLElement>(null), selected = useRef<HTMLDivElement>(null), scroll = useRef<HTMLDivElement>(null);
    const position = responses.findIndex(r => r.index === activeIndex);
    useEffect(() => { try {
        const n = Number(localStorage.getItem("evidence-panel-width"));
        if (n >= 300 && n <= 600)
            setWidth(n);
    }
    catch { } }, []);
    useEffect(() => { setExpanded([]); if (scroll.current) scroll.current.scrollTop = 0; setStage(stages.find(([key]) => result?.transparency?.[key]?.length)?.[0] ?? "cited_chunks"); }, [result]);
    useEffect(() => { if (selectedChunkId && result?.transparency) {
        const found = stages.find(([s]) => result.transparency?.[s]?.some(c => c.chunk_id === selectedChunkId));
        if (found)
            setStage(found[0]);
        setExpanded(old => old.includes(selectedChunkId) ? old : [...old, selectedChunkId]);
    } }, [result, selectedChunkId, selectionVersion]);
    useEffect(() => { if (isOpen && selectedChunkId && selected.current)
        selected.current.scrollIntoView({ block: "nearest" }); }, [isOpen, selectedChunkId, stage, selectionVersion, expanded]);
    useEffect(() => { if (!isOpen)
        return; const handle = (e: KeyboardEvent) => { if (e.key === "Escape")
        onClose(); }; window.addEventListener("keydown", handle); return () => window.removeEventListener("keydown", handle); }, [isOpen, onClose]);
    function resize(n: number) { const next = Math.max(300, Math.min(600, n)); setWidth(next); try {
        localStorage.setItem("evidence-panel-width", String(next));
    }
    catch { } }
    if (!isOpen)
        return null;
    const t = result?.transparency, meta = result?.retrieval_metadata;
    const chunks: ChunkTransparency[] = t?.[stage] ?? [];
    const count = (s: Stage) => t?.[s]?.length ?? (s === "retrieved_chunks" ? meta?.candidate_count : s === "reranked_chunks" ? meta?.reranked_count : s === "selected_chunks" ? meta?.selected_count : result?.citations?.length);
    const toggle = (id: string) => setExpanded(old => old.includes(id) ? old.filter(x => x !== id) : [...old, id]);
    return <><button type="button" className="sl-evidence-backdrop" aria-label="Close evidence overlay" onClick={onClose}/><aside ref={panel} className="sl-evidence" aria-label="Evidence and transparency" style={{ "--sl-evidence-width": `${width}px` } as React.CSSProperties}>
 <div className="sl-resize" role="separator" aria-label="Resize evidence panel" aria-orientation="vertical" aria-valuemin={300} aria-valuemax={600} aria-valuenow={width} tabIndex={0} onKeyDown={e => { if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        resize(width + (e.key === "ArrowLeft" ? 20 : -20));
    } }} onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); }} onPointerMove={e => { if (e.currentTarget.hasPointerCapture(e.pointerId))
        resize(window.innerWidth - e.clientX); }} onPointerUp={e => { if (e.currentTarget.hasPointerCapture(e.pointerId))
        e.currentTarget.releasePointerCapture(e.pointerId); }}/>
 <div className="drawer-header"><div><h2>Evidence &amp; transparency</h2><p className="drawer-subtitle">{turnLabel}</p></div><button type="button" className="icon-button" aria-label="Close evidence panel" onClick={onClose}><X size={18}/></button></div>
 {responses.length > 0 && <div className="sl-evidence-response-picker"><label htmlFor="evidence-response">Inspect response</label><select id="evidence-response" value={activeIndex ?? ""} onChange={e => { const n = Number(e.target.value); if (responses.some(r => r.index === n)) onSelectResponse?.(n); }}>{position < 0 && <option value="" disabled>Select a response</option>}{responses.map(r => <option key={r.index} value={r.index}>Response {r.index + 1} · {r.question}</option>)}</select>{position >= 0 && <p className="sl-small" title={responses[position].question}>{responses[position].question}</p>}<div className="sl-evidence-response-nav"><button type="button" className="text-button" disabled={position <= 0} onClick={() => onSelectResponse?.(responses[position - 1].index)}>← Previous</button><small>{position >= 0 ? `${position + 1} of ${responses.length}` : `${responses.length} responses`}</small><button type="button" className="text-button" disabled={position < 0 || position >= responses.length - 1} onClick={() => onSelectResponse?.(responses[position + 1].index)}>Next →</button></div></div>}
 <div className="sl-evidence-scroll" ref={scroll}>
 {!result ? <p className="muted">Select a response to inspect evidence.</p> : <><div className="sl-meta"><h3>Query understanding</h3><dl><dt>Query type</dt><dd>{result.query_type ?? "Unavailable"}</dd><dt>Classification confidence</dt><dd>{confidencePercent(result.query_classification_confidence) ?? "Unavailable"}</dd><dt>Answer confidence</dt><dd>{answerConfidenceLabel(result)}</dd><dt>Grounding</dt><dd>{result.grounding_status.replace(/_/g, " ")}</dd></dl>{confidencePercent(result.answer_confidence_score) === null && <p className="sl-small">Answer confidence is a qualitative tier; no numeric answer score was recorded.</p>}{meta?.rewritten_query && <p className="sl-small">Retrieval rewrite: {meta.rewritten_query}</p>}</div>
 <div className="sl-stages" role="group" aria-label="Evidence stages">{stages.map(([s, label]) => <button type="button" key={s} aria-pressed={stage === s} className={stage === s ? "sl-active" : ""} onClick={() => setStage(s)}><small>{label}</small><strong>{count(s) ?? "—"}</strong></button>)}</div>
 {!t && <p className="muted">Detailed transparency was not saved for this response. Available citation excerpts are shown below.</p>}
 {t && !chunks.length && <p className="muted">No chunks in this stage.</p>}
 {chunks.map(c => <div key={c.chunk_id} ref={selectedChunkId === c.chunk_id ? selected : undefined} id={`chunk-${c.chunk_id}`} className={`chunk-card ${selectedChunkId === c.chunk_id ? "chunk-selected" : ""}`} tabIndex={0}><div className="sl-row"><strong className="chunk-filename">{c.document_name}</strong><span className="sl-marker">{[...new Set(c.citation_markers ?? [])].join(", ")}</span></div><p className="sl-small">{c.page_number != null ? `Page ${c.page_number} · ` : ""}{c.section || ""}</p><p className="sl-small sl-break">Chunk {c.chunk_id}</p><p className="sl-score">Cosine: {Number.isFinite(c.retrieval_score) ? c.retrieval_score.toFixed(4) : "Unavailable"}</p><p className="sl-chunk-text">{expanded.includes(c.chunk_id) ? c.text : c.text.slice(0, 120) + (c.text.length > 120 ? "…" : "")}</p>{c.text.length > 120 && <button type="button" className="text-button chunk-expand-btn" aria-expanded={expanded.includes(c.chunk_id)} onClick={() => toggle(c.chunk_id)}>{expanded.includes(c.chunk_id) ? "Show less" : "Show full text"}</button>}</div>)}
 {!t && result.citations?.map(c => <div key={c.chunk_id} ref={selectedChunkId === c.chunk_id ? selected : undefined} id={`chunk-${c.chunk_id}`} className={`chunk-card ${selectedChunkId === c.chunk_id ? "chunk-selected" : ""}`}><strong>{c.filename}</strong><p className="sl-small">{c.page_number != null ? `Page ${c.page_number} · ` : ""}{c.section ?? ""}</p><p className="sl-break sl-small">Chunk {c.chunk_id}</p><p className="sl-chunk-text">{c.excerpt}</p></div>)}
 </>}
 </div></aside></>;
}