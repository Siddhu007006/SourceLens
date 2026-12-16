"use client";

import { RefreshCw, Upload, X } from "lucide-react";
import { KnowledgeDocument } from "@/lib/api";
import { formatBytes } from "@/lib/utils/formatters";

interface Props {
  documents: KnowledgeDocument[];
  selectedIds: string[];
  onSelect: (ids: string[]) => void;
  onRefresh: () => void;
  onDelete: (id: string) => void;
  onUpload: () => void;
  loading: boolean;
}

export function DocumentSidebar({
  documents,
  selectedIds,
  onSelect,
  onRefresh,
  onDelete,
  onUpload,
  loading,
}: Props) {
  return (
    <aside className="app-sidebar">
      <div className="panel-header">
        <h2 className="panel-title">Knowledge Base</h2>
        <span className="badge badge-info">{documents.length}</span>
      </div>

      <div className="panel-body">
        <button className="btn btn-primary" onClick={onUpload} style={{ width: "100%", marginBottom: "16px" }}>
          <Upload size={16} />
          Upload Documents
        </button>

        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "12px" }}>
          <span className="text-sm text-secondary">Documents</span>
          <button className="btn-ghost btn-sm" onClick={onRefresh}>
            <RefreshCw size={14} />
          </button>
        </div>

        {loading ? (
          <div className="empty-state">
            <div className="spinner" />
          </div>
        ) : documents.length === 0 ? (
          <div className="empty-state">
            <div className="empty-state-icon">
              <Upload size={24} />
            </div>
            <p className="empty-state-description">No documents yet. Upload your first source.</p>
          </div>
        ) : (
          <div className="document-list">
            {documents.map((doc) => (
              <div className="document-item" key={doc.document_id}>
                <input
                  type="checkbox"
                  className="document-checkbox"
                  checked={selectedIds.includes(doc.document_id)}
                  onChange={(e) => {
                    if (e.target.checked) {
                      onSelect([...selectedIds, doc.document_id]);
                    } else {
                      onSelect(selectedIds.filter((id) => id !== doc.document_id));
                    }
                  }}
                  aria-label={`Select ${doc.filename}`}
                />
                <div className="document-icon">{doc.file_type.toUpperCase()}</div>
                <div className="document-info">
                  <div className="document-name">{doc.filename}</div>
                  <div className="document-meta">
                    {doc.chunk_count} chunks � {formatBytes(doc.size_bytes)}
                  </div>
                </div>
                <button
                  className="btn-icon btn-ghost"
                  onClick={() => onDelete(doc.document_id)}
                  aria-label={`Delete ${doc.filename}`}
                >
                  <X size={16} />
                </button>
              </div>
            ))}
          </div>
        )}

        <p className="text-xs text-secondary" style={{ marginTop: "16px", textAlign: "center" }}>
          {selectedIds.length > 0
            ? `${selectedIds.length} selected`
            : "No selection � searches all documents"}
        </p>
      </div>
    </aside>
  );
}