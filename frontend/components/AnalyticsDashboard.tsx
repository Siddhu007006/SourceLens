"use client";
import { useState, useEffect } from "react";
import { RefreshCw, BarChart3, AlertTriangle, TrendingUp, Database } from "lucide-react";
import type { AnalyticsOverview, QueryAnalytics, KnowledgeGapSummary, RetrievalQualityMetrics, DomainAnalytics } from "@/lib/api";

type Props = { connected: boolean | null; onRefresh: () => void };

type Tab = "overview" | "queries" | "gaps" | "retrieval" | "domains";

type Filters = {
  domain: string;
  queryType: string;
  startDate: string;
  endDate: string;
  confidence: string;
  resolutionStatus: string;
};

export default function AnalyticsDashboard({ connected, onRefresh }: Props) {
  const [activeTab, setActiveTab] = useState<Tab>("overview");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [overview, setOverview] = useState<AnalyticsOverview | null>(null);
  const [queryAnalytics, setQueryAnalytics] = useState<QueryAnalytics | null>(null);
  const [gaps, setGaps] = useState<KnowledgeGapSummary | null>(null);
  const [retrievalQuality, setRetrievalQuality] = useState<RetrievalQualityMetrics | null>(null);
  const [domainAnalytics, setDomainAnalytics] = useState<DomainAnalytics[]>([]);
  const [availableDomains, setAvailableDomains] = useState<string[]>([]);

  const [filters, setFilters] = useState<Filters>({
    domain: "",
    queryType: "",
    startDate: "",
    endDate: "",
    confidence: "",
    resolutionStatus: ""
  });

  const buildQueryString = (params: Record<string, string>) => {
    const searchParams = new URLSearchParams();
    Object.entries(params).forEach(([key, value]) => {
      if (value) searchParams.append(key, value);
    });
    return searchParams.toString();
  };

  const loadAnalytics = async (tab: Tab) => {
    if (!connected) return;

    setLoading(true);
    setError(null);

    try {
      const baseUrl = "/api/v1/analytics";
      const qs = buildQueryString({
        domain: filters.domain,
        query_type: filters.queryType,
        start_date: filters.startDate,
        end_date: filters.endDate,
        confidence: filters.confidence,
        resolution_status: filters.resolutionStatus
      });

      const url = qs ? `${baseUrl}/${tab}?${qs}` : `${baseUrl}/${tab}`;

      switch (tab) {
        case "overview":
          const overviewRes = await fetch(url);
          if (overviewRes.ok) setOverview(await overviewRes.json());
          break;
        case "queries":
          const queryRes = await fetch(url);
          if (queryRes.ok) setQueryAnalytics(await queryRes.json());
          break;
        case "gaps":
          const gapsRes = await fetch(url);
          if (gapsRes.ok) setGaps(await gapsRes.json());
          break;
        case "retrieval":
          const retrievalRes = await fetch(url);
          if (retrievalRes.ok) setRetrievalQuality(await retrievalRes.json());
          break;
        case "domains":
          const domainRes = await fetch(url);
          if (domainRes.ok) setDomainAnalytics(await domainRes.json());
          break;
      }
    } catch (e) {
      setError(`Failed to load analytics: ${e}`);
    } finally {
      setLoading(false);
    }
  };

  const loadAvailableDomains = async () => {
    if (!connected) return;
    try {
      const res = await fetch("/api/v1/analytics/domains");
      if (res.ok) {
        const data = await res.json();
        setAvailableDomains(data.map((d: DomainAnalytics) => d.domain));
      }
    } catch (e) {
      console.error("Failed to load domains:", e);
    }
  };

  const resetFilters = () => {
    setFilters({
      domain: "",
      queryType: "",
      startDate: "",
      endDate: "",
      confidence: "",
      resolutionStatus: ""
    });
  };

  useEffect(() => {
    loadAnalytics(activeTab);
  }, [activeTab, connected, JSON.stringify(filters)]);

  useEffect(() => {
    loadAvailableDomains();
  }, [connected]);

  const handleRefresh = () => {
    loadAnalytics(activeTab);
    onRefresh();
  };

  if (!connected) {
    return (
      <section className="sl-library-view sl-dashboard" aria-label="Analytics Dashboard">
        <div className="sl-view-head">
          <div><h2>Analytics</h2><p className="muted">Query analytics and knowledge gap detection.</p></div>
        </div>
        <p className="muted">Analytics unavailable - backend not connected.</p>
      </section>
    );
  }

  return (
    <section className="sl-library-view sl-dashboard" aria-label="Analytics Dashboard">
      <div className="sl-view-head">
        <div><h2>Analytics</h2><p className="muted">Query analytics and knowledge gap detection.</p></div>
        <button type="button" className="button button-secondary" disabled={loading} onClick={handleRefresh}>
          <RefreshCw size={15}/> Refresh
        </button>
      </div>

      {error && <p className="notice notice-error" role="alert">{error}</p>}

      <div className="sl-dash-filters">
        <select
          value={filters.domain}
          onChange={(e) => setFilters({...filters, domain: e.target.value})}
          className="sl-filter-select"
        >
          <option value="">All Domains</option>
          {availableDomains.map((d) => (
            <option key={d} value={d}>{d}</option>
          ))}
        </select>

        <select
          value={filters.queryType}
          onChange={(e) => setFilters({...filters, queryType: e.target.value})}
          className="sl-filter-select"
        >
          <option value="">All Query Types</option>
          <option value="factual">Factual</option>
          <option value="procedural">Procedural</option>
          <option value="policy">Policy</option>
          <option value="clarification">Clarification</option>
        </select>

        <input
          type="date"
          value={filters.startDate}
          onChange={(e) => setFilters({...filters, startDate: e.target.value})}
          className="sl-filter-input"
          placeholder="Start Date"
        />

        <input
          type="date"
          value={filters.endDate}
          onChange={(e) => setFilters({...filters, endDate: e.target.value})}
          className="sl-filter-input"
          placeholder="End Date"
        />

        <select
          value={filters.confidence}
          onChange={(e) => setFilters({...filters, confidence: e.target.value})}
          className="sl-filter-select"
        >
          <option value="">All Confidence Levels</option>
          <option value="HIGH">High</option>
          <option value="MODERATE">Moderate</option>
          <option value="LOW">Low</option>
        </select>

        <select
          value={filters.resolutionStatus}
          onChange={(e) => setFilters({...filters, resolutionStatus: e.target.value})}
          className="sl-filter-select"
        >
          <option value="">All Resolution Statuses</option>
          <option value="successfully_resolved">Successfully Resolved</option>
          <option value="partially_supported">Partially Supported</option>
          <option value="low_confidence">Low Confidence</option>
          <option value="insufficient_evidence">Insufficient Evidence</option>
          <option value="unanswered">Unanswered</option>
          <option value="clarification_required">Clarification Required</option>
          <option value="system_failure">System Failure</option>
          <option value="provider_failure">Provider Failure</option>
        </select>

        <button
          type="button"
          className="text-button"
          onClick={resetFilters}
          disabled={!filters.domain && !filters.queryType && !filters.startDate && !filters.endDate && !filters.confidence && !filters.resolutionStatus}
        >
          Reset Filters
        </button>
      </div>

      <div className="sl-dash-tabs">
        <button
          type="button"
          className={`sl-tab ${activeTab === "overview" ? "sl-tab-active" : ""}`}
          onClick={() => setActiveTab("overview")}
        >
          <BarChart3 size={14}/> Overview
        </button>
        <button
          type="button"
          className={`sl-tab ${activeTab === "queries" ? "sl-tab-active" : ""}`}
          onClick={() => setActiveTab("queries")}
        >
          <TrendingUp size={14}/> Queries
        </button>
        <button
          type="button"
          className={`sl-tab ${activeTab === "gaps" ? "sl-tab-active" : ""}`}
          onClick={() => setActiveTab("gaps")}
        >
          <AlertTriangle size={14}/> Knowledge Gaps
        </button>
        <button
          type="button"
          className={`sl-tab ${activeTab === "retrieval" ? "sl-tab-active" : ""}`}
          onClick={() => setActiveTab("retrieval")}
        >
          <Database size={14}/> Retrieval Quality
        </button>
        <button
          type="button"
          className={`sl-tab ${activeTab === "domains" ? "sl-tab-active" : ""}`}
          onClick={() => setActiveTab("domains")}
        >
          <Database size={14}/> Domains
        </button>
      </div>

      {loading && <p className="muted">Loading analytics...</p>}

      {!loading && activeTab === "overview" && overview && (
        <OverviewView overview={overview} />
      )}

      {!loading && activeTab === "queries" && queryAnalytics && (
        <QueryAnalyticsView analytics={queryAnalytics} />
      )}

      {!loading && activeTab === "gaps" && gaps && (
        <KnowledgeGapsView gaps={gaps} />
      )}

      {!loading && activeTab === "retrieval" && retrievalQuality && (
        <RetrievalQualityView metrics={retrievalQuality} />
      )}

      {!loading && activeTab === "domains" && domainAnalytics && (
        <DomainAnalyticsView domains={domainAnalytics} />
      )}
    </section>
  );
}

function OverviewView({ overview }: { overview: AnalyticsOverview }) {
  return (
    <>
      <h3 className="sl-dash-heading">Overview</h3>
      <div className="sl-dash-grid sl-dash-kpis">
        <div className="sl-dash-card">
          <small>Total queries</small>
          <strong className="sl-kpi">{overview.total_queries}</strong>
        </div>
        <div className="sl-dash-card">
          <small>Resolved</small>
          <strong className="sl-kpi">{overview.resolved_queries}</strong>
        </div>
        <div className="sl-dash-card">
          <small>Unanswered</small>
          <strong className="sl-kpi">{overview.unanswered_queries}</strong>
        </div>
        <div className="sl-dash-card">
          <small>Low confidence</small>
          <strong className="sl-kpi">{overview.low_confidence_responses}</strong>
        </div>
        <div className="sl-dash-card">
          <small>Clarifications</small>
          <strong className="sl-kpi">{overview.clarification_frequency}</strong>
        </div>
        <div className="sl-dash-card">
          <small>Mean confidence</small>
          <strong className="sl-kpi">
            {overview.mean_numeric_confidence !== null
              ? `${(overview.mean_numeric_confidence * 100).toFixed(1)}%`
              : "Unavailable"}
          </strong>
        </div>
        <div className="sl-dash-card">
          <small>Knowledge gaps</small>
          <strong className="sl-kpi">{overview.identified_knowledge_gaps}</strong>
        </div>
      </div>
    </>
  );
}

function QueryAnalyticsView({ analytics }: { analytics: QueryAnalytics }) {
  return (
    <>
      <h3 className="sl-dash-heading">Query Analytics</h3>
      <div className="sl-dash-grid">
        <section className="sl-dash-card">
          <h3>Classification Distribution</h3>
          {Object.entries(analytics.classification_distribution).map(([type, count]) => (
            <div key={type} className="sl-row">
              <span>{type}</span>
              <strong>{count}</strong>
            </div>
          ))}
        </section>
        <section className="sl-dash-card">
          <h3>Resolution Outcomes</h3>
          {Object.entries(analytics.resolution_outcome_distribution).map(([status, count]) => (
            <div key={status} className="sl-row">
              <span>{status.replace(/_/g, " ")}</span>
              <strong>{count}</strong>
            </div>
          ))}
        </section>
        <section className="sl-dash-card">
          <h3>Frequent Queries</h3>
          {analytics.frequent_queries.map((fq, i) => (
            <div key={i} className="sl-row">
              <span title={fq.original_query}>{fq.original_query.length > 50 ? fq.original_query.slice(0, 50) + "..." : fq.original_query}</span>
              <strong>{fq.frequency}</strong>
            </div>
          ))}
        </section>
        <section className="sl-dash-card">
          <h3>Recurring Themes</h3>
          {analytics.recurring_themes.map((theme, i) => (
            <div key={i} className="sl-row">
              <span>{theme.theme_name}</span>
              <strong>{theme.query_count}</strong>
            </div>
          ))}
        </section>
      </div>
    </>
  );
}

function KnowledgeGapsView({ gaps }: { gaps: KnowledgeGapSummary }) {
  const [expandedGap, setExpandedGap] = useState<string | null>(null);

  return (
    <>
      <h3 className="sl-dash-heading">Knowledge Gaps</h3>
      <p className="muted">
        {gaps.total_gaps} potential knowledge gaps detected across {Object.keys(gaps.gaps_by_domain).length} domains.
      </p>
      <div className="sl-dash-grid">
        <section className="sl-dash-card">
          <h3>Gaps by Domain</h3>
          {Object.entries(gaps.gaps_by_domain).map(([domain, count]) => (
            <div key={domain} className="sl-row">
              <span>{domain}</span>
              <strong>{count}</strong>
            </div>
          ))}
        </section>
        <section className="sl-dash-card" style={{ gridColumn: "span 2" }}>
          <h3>Detected Gaps</h3>
          {gaps.gaps.length === 0 ? (
            <p className="muted">No knowledge gaps detected.</p>
          ) : (
            gaps.gaps.map((gap, i) => (
              <div key={i} className="sl-dash-gap">
                <div className="sl-row">
                  <strong>{gap.topic}</strong>
                  <small>{gap.knowledge_domain || "Unclassified"}</small>
                </div>
                <p className="muted">{gap.explanation}</p>
                <div className="sl-row">
                  <small>Frequency: {gap.query_frequency}</small>
                  <small>Insufficient: {gap.insufficient_evidence_count}</small>
                  <small>Low confidence: {gap.low_confidence_count}</small>
                </div>
                <div className="sl-row">
                  <small>First: {new Date(gap.first_occurrence).toLocaleDateString()}</small>
                  <small>Latest: {new Date(gap.latest_occurrence).toLocaleDateString()}</small>
                </div>
                {gap.query_references && gap.query_references.length > 0 && (
                  <div className="sl-gap-actions">
                    <button
                      type="button"
                      className="text-button"
                      onClick={() => setExpandedGap(expandedGap === gap.gap_id ? null : gap.gap_id)}
                    >
                      {expandedGap === gap.gap_id ? "Hide queries" : `View ${gap.query_references.length} queries`}
                    </button>
                  </div>
                )}
                {expandedGap === gap.gap_id && gap.query_references && (
                  <div className="sl-gap-queries">
                    <h4>Contributing Queries</h4>
                    {gap.query_references.map((ref, j) => (
                      <div key={j} className="sl-gap-query">
                        <div className="sl-row">
                          <strong>{ref.original_query || ref.refined_query}</strong>
                          <small>{new Date(ref.timestamp).toLocaleString()}</small>
                        </div>
                        <div className="sl-row">
                          <small>Status: {ref.resolution_status?.replace(/_/g, " ")}</small>
                          <small>Confidence: {ref.confidence_level}</small>
                        </div>
                        {ref.conversation_id && (
                          <button
                            type="button"
                            className="text-button"
                            onClick={() => {
                              window.location.href = `/?conversation=${ref.conversation_id}`;
                            }}
                          >
                            Open conversation
                          </button>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ))
          )}
        </section>
      </div>
    </>
  );
}

function RetrievalQualityView({ metrics }: { metrics: RetrievalQualityMetrics }) {
  return (
    <>
      <h3 className="sl-dash-heading">Retrieval Quality</h3>
      <div className="sl-dash-grid sl-dash-kpis">
        <div className="sl-dash-card">
          <small>Success rate</small>
          <strong className="sl-kpi">{(metrics.retrieval_success_rate * 100).toFixed(1)}%</strong>
        </div>
        <div className="sl-dash-card">
          <small>Insufficient rate</small>
          <strong className="sl-kpi">{(metrics.insufficient_evidence_rate * 100).toFixed(1)}%</strong>
        </div>
        <div className="sl-dash-card">
          <small>Mean cosine</small>
          <strong className="sl-kpi">
            {metrics.mean_cosine_similarity !== null
              ? metrics.mean_cosine_similarity.toFixed(4)
              : "Unavailable"}
          </strong>
        </div>
        <div className="sl-dash-card">
          <small>Mean latency</small>
          <strong className="sl-kpi">
            {metrics.mean_query_latency_ms !== null
              ? `${metrics.mean_query_latency_ms.toFixed(0)}ms`
              : "Unavailable"}
          </strong>
        </div>
      </div>
      <div className="sl-dash-grid">
        <section className="sl-dash-card">
          <h3>Stage Counts</h3>
          <div className="sl-row"><span>Retrieved</span><strong>{metrics.retrieved_chunks_total}</strong></div>
          <div className="sl-row"><span>Reranked</span><strong>{metrics.reranked_chunks_total}</strong></div>
          <div className="sl-row"><span>Selected</span><strong>{metrics.selected_chunks_total}</strong></div>
          <div className="sl-row"><span>Cited</span><strong>{metrics.cited_chunks_total}</strong></div>
        </section>
        <section className="sl-dash-card">
          <h3>Grounding Distribution</h3>
          {Object.entries(metrics.grounding_distribution).map(([status, count]) => (
            <div key={status} className="sl-row">
              <span>{status.replace(/_/g, " ")}</span>
              <strong>{count}</strong>
            </div>
          ))}
        </section>
      </div>
    </>
  );
}

function DomainAnalyticsView({ domains }: { domains: DomainAnalytics[] }) {
  return (
    <>
      <h3 className="sl-dash-heading">Domain Analytics</h3>
      {domains.length === 0 ? (
        <p className="muted">No domain data available.</p>
      ) : (
        <div className="sl-dash-grid">
          {domains.map((domain, i) => (
            <section className="sl-dash-card" key={i}>
              <h3>{domain.domain}</h3>
              <div className="sl-row"><span>Documents</span><strong>{domain.document_count}</strong></div>
              <div className="sl-row"><span>Queries</span><strong>{domain.query_volume}</strong></div>
              <div className="sl-row"><span>Gaps</span><strong>{domain.knowledge_gaps}</strong></div>
              <div className="sl-row">
                <span>Mean confidence</span>
                <strong>
                  {domain.mean_confidence !== null
                    ? `${(domain.mean_confidence * 100).toFixed(1)}%`
                    : "Unavailable"}
                </strong>
              </div>
            </section>
          ))}
        </div>
      )}
    </>
  );
}