"use client";

import { X, ChevronDown, ChevronRight } from "lucide-react";
import { useState, useEffect } from "react";
import { ChunkTransparency, TransparencyPanel } from "@/lib/api";

type EvidenceDrawerProps = {
  isOpen: boolean;
  onClose: () => void;
  transparency: TransparencyPanel | null;
  selectedChunkId: string | null;
};

type StageFilter = "all" | "retrieved" | "reranked" | "selected" | "cited";

export default function EvidenceDrawer({
  isOpen,
  onClose,
  transparency,
  selectedChunkId,
}: EvidenceDrawerProps) {
  const [stage, setStage] = useState<StageFilter>("cited");
  const [expandedChunks, setExpandedChunks] = useState<Set<string>>(new Set());

  // Handle Escape key to close drawer
  useEffect(() => {
    if (!isOpen) return;

    const handleEscape = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };

    document.addEventListener("keydown", handleEscape);
    return () => document.removeEventListener("keydown", handleEscape);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const toggleChunkExpand = (chunkId: string) => {
    setExpandedChunks((prev) => {
      const next = new Set(prev);
      if (next.has(chunkId)) {
        next.delete(chunkId);
      } else {
        next.add(chunkId);
      }
      return next;
    });
  };

  const getChunksForStage = (): ChunkTransparency[] => {
    if (!transparency) return [];

    switch (stage) {
      case "retrieved":
        return transparency.retrieved_chunks;
      case "reranked":
        return transparency.reranked_chunks;
      case "selected":
        return transparency.selected_chunks;
      case "cited":
        return transparency.cited_chunks;
      case "all":
        const allChunks = new Map<string, ChunkTransparency>();
        [...transparency.retrieved_chunks, ...transparency.reranked_chunks, ...transparency.selected_chunks, ...transparency.cited_chunks].forEach(chunk => {
          allChunks.set(chunk.chunk_id, chunk);
        });
        return Array.from(allChunks.values());
      default:
        return transparency.cited_chunks;
    }
  };

  const chunks = getChunksForStage();
  const hasTransparency = transparency !== null;

  return (
    <>
      <div className="drawer-overlay" onClick={onClose} />
      <aside className="evidence-drawer" role="dialog" aria-label="Evidence and transparency">
        <div className="drawer-header">
          <div>
            <h2>Evidence & Transparency</h2>
            <p className="drawer-subtitle">
              {hasTransparency ? `${chunks.length} chunk${chunks.length !== 1 ? "s" : ""}` : "No data available"}
            </p>
          </div>
          <button className="icon-button" onClick={onClose} aria-label="Close drawer">
            <X size={20} />
          </button>
        </div>

        <div className="drawer-content">
          {!hasTransparency ? (
            <div className="empty-state">
              <p className="muted">No transparency data available for this response.</p>
            </div>
          ) : (
            <>
              <div className="stage-filter" role="tablist" aria-label="Evidence stages">
                <button
                  role="tab"
                  aria-selected={stage === "cited"}
                  className={stage === "cited" ? "active" : ""}
                  onClick={() => setStage("cited")}
                >
                  Cited ({transparency.cited_chunks.length})
                </button>
                <button
                  role="tab"
                  aria-selected={stage === "selected"}
                  className={stage === "selected" ? "active" : ""}
                  onClick={() => setStage("selected")}
                >
                  Context ({transparency.selected_chunks.length})
                </button>
                <button
                  role="tab"
                  aria-selected={stage === "reranked"}
                  className={stage === "reranked" ? "active" : ""}
                  onClick={() => setStage("reranked")}
                >
                  Reranked ({transparency.reranked_chunks.length})
                </button>
                <button
                  role="tab"
                  aria-selected={stage === "retrieved"}
                  className={stage === "retrieved" ? "active" : ""}
                  onClick={() => setStage("retrieved")}
                >
                  Retrieved ({transparency.retrieved_chunks.length})
                </button>
              </div>

              <div className="chunk-list" role="tabpanel">
                {chunks.length === 0 ? (
                  <p className="muted empty-state">No chunks in this stage.</p>
                ) : (
                  chunks.map((chunk) => {
                    const isExpanded = expandedChunks.has(chunk.chunk_id);
                    const isSelected = chunk.chunk_id === selectedChunkId;
                    const excerpt = chunk.text.length > 200 ? chunk.text.slice(0, 200) + "..." : chunk.text;

                    return (
                      <div
                        key={chunk.chunk_id}
                        className={`chunk-card ${isSelected ? "chunk-selected" : ""}`}
                        id={`chunk-${chunk.chunk_id}`}
                        tabIndex={isSelected ? 0 : -1}
                      >
                        <div className="chunk-header">
                          <div className="chunk-title-row">
                            <strong className="chunk-filename">{chunk.document_name}</strong>
                            {chunk.citation_markers.length > 0 && (
                              <div className="chunk-markers">
                                {chunk.citation_markers.map((marker) => (
                                  <span key={marker} className="citation-marker-small">
                                    {marker}
                                  </span>
                                ))}
                              </div>
                            )}
                          </div>
                          <div className="chunk-meta">
                            {chunk.page_number && <span>p.{chunk.page_number}</span>}
                            {chunk.section && <span>{chunk.section}</span>}
                            <span className="chunk-id-short">{chunk.chunk_id.slice(0, 8)}</span>
                          </div>
                        </div>

                        <div className="chunk-scores">
                          <div className="score-item">
                            <span className="score-label">Cosine</span>
                            <span className="score-value">{chunk.retrieval_score.toFixed(4)}</span>
                          </div>
                          {chunk.was_cited && (
                            <span className="cited-badge">Cited</span>
                          )}
                        </div>

                        <div className="chunk-text">
                          <p>{isExpanded ? chunk.text : excerpt}</p>
                        </div>

                        <button
                          className="text-button chunk-expand-btn"
                          onClick={() => toggleChunkExpand(chunk.chunk_id)}
                          aria-expanded={isExpanded}
                          aria-label={isExpanded ? "Show less" : "Show full text"}
                        >
                          {isExpanded ? (
                            <>
                              <ChevronDown size={14} /> Show less
                            </>
                          ) : (
                            <>
                              <ChevronRight size={14} /> Show full text
                            </>
                          )}
                        </button>
                      </div>
                    );
                  })
                )}
              </div>
            </>
          )}
        </div>
      </aside>
    </>
  );
}