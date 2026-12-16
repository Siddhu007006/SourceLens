"use client";

export function Header({ backendConnected }: { backendConnected: boolean | null }) {
  return (
    <header className="app-header">
      <div className="brand">
        <div className="brand-mark">SL</div>
        <div className="brand-text">
          <div className="brand-title">SourceLens</div>
          <div className="brand-subtitle">Ask. Explore. Understand.</div>
        </div>
      </div>

      <div className="status-indicator">
        <span
          className={`status-dot ${
            backendConnected === null
              ? "status-dot-checking"
              : backendConnected
              ? ""
              : "status-dot-inactive"
          }`}
        />
        <span>
          {backendConnected === null
            ? "Checking..."
            : backendConnected
            ? "Connected"
            : "Disconnected"}
        </span>
      </div>
    </header>
  );
}