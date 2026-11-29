import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import {
  TrendingUp,
  Sparkles,
  Send,
  Sliders,
  Bot,
  User as UserIcon,
  Download,
  FileSpreadsheet,
  RefreshCw,
  Zap,
  Calendar,
  Layers,
  ArrowLeft,
  ArrowRight,
  ShieldAlert,
  CheckCircle,
  Database,
  BarChart2,
  Trash2,
  Activity,
  AlertTriangle,
  Lightbulb,
  DollarSign,
  HelpCircle,
} from "lucide-react";

import {
  exportDataset,
  getCachedDatasets,
  getDatasets,
  getForecastCandidates,
  runScenarioForecast,
} from "../services/api";
import SEOHead from "../components/SEOHead";
import SimpleForecast from "../components/SimpleForecast";

// Format inline tokens without raw markdown asterisks
function formatInlineTokens(str) {
  if (!str) return null;
  const cleanStr = String(str)
    .replace(/\s+/g, " ")
    .replace(/\s*([,:;])\s*/g, "$1 ")
    .replace(/([a-zA-Z0-9])\(/g, "$1 (")
    .replace(/\)([a-zA-Z0-9])/g, ") $1")
    .trim();

  const parts = cleanStr.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <span key={idx} style={{ padding: "0 2px" }}>
          <code className="mono ai-inline-code">
            {part.slice(1, -1)}
          </code>
        </span>
      );
    }
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return (
        <span key={idx} style={{ padding: "0 2px" }}>
          <strong style={{ color: "inherit", fontWeight: 700 }}>
            {part.slice(2, -2)}
          </strong>
        </span>
      );
    }
    return part.replace(/\*{1,3}/g, "").replace(/#{1,4}\s*/g, "");
  });
}

function renderFormattedAiText(text) {
  if (!text) return null;
  let clean = String(text).trim();

  // Strip bullet markers and hashes
  clean = clean.replace(/^[•\-*\u2022\u25E6\u2043\u2219]+\s*/, "");
  clean = clean.replace(/^\d+[.)]\s*/, "");
  clean = clean.replace(/^#{1,4}\s*/, "");

  // Match patterns like "Topic: Description" or "**Topic:** Description"
  const titleRegex = /^(\*{0,2})([A-Za-z0-9\s_()`/.,'"-]+?)(:?\*{1,2}:?|:)\s*(.*)$/s;
  const match = clean.match(titleRegex);

  if (match) {
    let rawTitle = match[2].replace(/\*+/g, "").trim();
    let body = match[4].replace(/^\*+/, "").replace(/\*+$/, "").trim();
    rawTitle = rawTitle.replace(/:$/, "").trim();

    return (
      <span style={{ display: "inline" }}>
        <strong style={{ fontWeight: 600, color: "inherit" }}>
          {formatInlineTokens(rawTitle)}:
        </strong>{" "}
        <span>{formatInlineTokens(body)}</span>
      </span>
    );
  }

  return formatInlineTokens(clean);
}


export default function Forecast() {
  const { datasetId } = useParams();
  const navigate = useNavigate();
  const chatScrollRef = useRef(null);

  // Dataset states
  const [datasets, setDatasets] = useState(() => getCachedDatasets());
  const [selectedDatasetId, setSelectedDatasetId] = useState(datasetId ? Number(datasetId) : null);
  const [selectedDataset, setSelectedDataset] = useState(null);

  // Metadata & candidate columns
  const [candidates, setCandidates] = useState({ date_columns: [], numeric_columns: [] });
  const [targetColumn, setTargetColumn] = useState("");
  const [dateColumn, setDateColumn] = useState("");
  const [forecastHorizon, setForecastHorizon] = useState(60);

  // Conversational Chat Memory
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      content:
        "Ask a 'what if' question about your numbers, for example *'What if I raise prices by 10% next month?'* I will show your normal forecast next to the what-if.",
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    },
  ]);
  const [inputValue, setInputValue] = useState("");
  const [isAnalyzing, setIsAnalyzing] = useState(false);

  // Simulation & Dual-Inference Results
  const [scenarioResult, setScenarioResult] = useState(null);
  const [pinnedScenarios, setPinnedScenarios] = useState([]);
  const [hoveredPoint, setHoveredPoint] = useState(null);
  const [hoveredBar, setHoveredBar] = useState(null);
  const [exporting, setExporting] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [canForecast, setCanForecast] = useState(true); // false when the file has no dates to forecast over

  const togglePinScenario = (scen) => {
    if (!scen) return;
    setPinnedScenarios((prev) => {
      const exists = prev.some((p) => p.scenario_name === scen.scenario_name);
      if (exists) {
        return prev.filter((p) => p.scenario_name !== scen.scenario_name);
      }
      if (prev.length >= 3) {
        return [...prev.slice(1), scen];
      }
      return [...prev, scen];
    });
  };


  // Dynamic suggestions tailored to dataset columns
  const suggestedPrompts = useMemo(() => {
    const numCols = candidates.numeric_columns || [];
    const target = targetColumn || (numCols[0] || "revenue");
    const drivers = numCols.filter((c) => c !== target);
    const primaryDriver = drivers[0] || (numCols[1] || target);

    return [
      `If we increase ${primaryDriver.replace(/_/g, " ")} by 15% next quarter, how will it impact ${target.replace(/_/g, " ")}?`,
      `What happens if ${primaryDriver.replace(/_/g, " ")} drops by 10% next month?`,
      `Simulate a 20% growth in ${primaryDriver.replace(/_/g, " ")} over next 60 days`,
      `What if we cut ${primaryDriver.replace(/_/g, " ")} budget by 15% next quarter?`,
    ];
  }, [candidates, targetColumn]);

  // Load datasets on mount
  useEffect(() => {
    const fetchDatasets = async () => {
      try {
        const res = await getDatasets();
        const dataList = res.data || [];
        setDatasets(dataList);

        if (!selectedDatasetId && dataList.length > 0) {
          setSelectedDatasetId(dataList[0].id);
        }
      } catch (err) {
        console.error("Failed to load datasets:", err);
      }
    };
    fetchDatasets();
  }, []);

  // Update selected dataset and candidates
  useEffect(() => {
    if (!selectedDatasetId || datasets.length === 0) return;
    const current = datasets.find((d) => d.id === Number(selectedDatasetId));
    setSelectedDataset(current || null);

    if (current) {
      getForecastCandidates(current.id)
        .then((data) => {
          setCandidates(data);
          if (data.recommended_target) setTargetColumn(data.recommended_target);
          if (data.recommended_date) setDateColumn(data.recommended_date);
        })
        .catch((err) => console.warn("Forecast candidates error:", err));
    }
  }, [selectedDatasetId, datasets]);

  // Sync route param with state
  useEffect(() => {
    if (datasetId) {
      setSelectedDatasetId(Number(datasetId));
    }
  }, [datasetId]);

  // Auto-scroll chat to bottom
  useEffect(() => {
    if (chatScrollRef.current) {
      chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight;
    }
  }, [messages, isAnalyzing]);

  // Submit Query to Agentic Pipeline
  const handleSendQuery = async (queryText) => {
    const query = (queryText || inputValue).trim();
    if (!query || !selectedDatasetId || isAnalyzing) return;

    const userMsg = {
      role: "user",
      content: query,
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    };

    setMessages((prev) => [...prev, userMsg]);
    setInputValue("");
    setIsAnalyzing(true);
    setErrorMessage("");

    try {
      const chatHistoryPayload = messages
        .filter((m) => m.role === "user" || m.role === "assistant")
        .map((m) => ({ role: m.role, content: m.content }));

      const res = await runScenarioForecast(selectedDatasetId, {
        query,
        chat_history: chatHistoryPayload,
        target_column: targetColumn || null,
        date_column: dateColumn || null,
        forecast_horizon: Number(forecastHorizon) || 60,
      });

      setScenarioResult(res);
      if (res.target_column) setTargetColumn(res.target_column);
      if (res.date_column) setDateColumn(res.date_column);

      const sign = res.metrics.cumulative_delta >= 0 ? "+" : "";
      const pctSign = res.metrics.average_pct_variance >= 0 ? "+" : "";
      const deltaFormatted = Number(res.metrics.cumulative_delta || 0).toLocaleString();

      const assistantMsg = {
        role: "assistant",
        content: `Executed **${res.scenario_name}** simulation (${res.target_column}). Net projected bottom-line impact: **${sign}${deltaFormatted}** (${pctSign}${res.metrics.average_pct_variance}% variance vs baseline).`,
        scenario: res,
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      };

      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err) {
      console.error("Scenario forecast error:", err);
      const errText =
        err.response?.data?.detail ||
        "The Agentic Forecasting Engine encountered an error parsing this scenario. Please ensure the dataset contains numeric features.";
      setErrorMessage(errText);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Simulation notice: ${errText}`,
          isError: true,
          timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
      ]);
    } finally {
      setIsAnalyzing(false);
    }
  };

  // Export Dataset
  const handleExport = async (format) => {
    if (!selectedDatasetId) return;

    try {
      setExporting(true);
      const res = await exportDataset(selectedDatasetId, format);
      const blob = new Blob([res.data]);
      const downloadUrl = window.URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = downloadUrl;
      link.setAttribute(
        "download",
        `${selectedDataset?.name || "scenario"}_dual_forecast.${format === "excel" ? "xlsx" : format}`
      );
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(downloadUrl);
    } catch (err) {
      console.error("Export error:", err);
      setErrorMessage("Failed to export forecast data.");
    } finally {
      setExporting(false);
    }
  };

  const handleResetChat = () => {
    setMessages([
      {
        role: "assistant",
        content:
          "Started over. Ask a new 'what if' question whenever you are ready.",
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      },
    ]);
    setScenarioResult(null);
  };

  return (
    <main className="dashboard analysis-page" style={{ paddingBottom: "40px" }}>
      <SEOHead
        title="Forecast: what will happen next?"
        description="See where your sales or numbers are heading, then test what-if ideas before you act on them."
        canonicalUrl="https://www.cyphercorp.in/forecast"
      />

      {/* =========================
          HEADER (Matches CypherCorp Theme)
      ========================= */}
      <section className="analysis-header" style={{ marginBottom: "20px" }}>
        <div className="analysis-header-top">
          <button className="analysis-back-btn" onClick={() => navigate("/datasets")}>
            <ArrowLeft size={15} />
            <span>Back to datasets</span>
          </button>

          {datasets.length > 0 && (
            <div className="dataset-selector-wrapper">
              <label className="eyebrow">YOUR FILE</label>
              <div className="dataset-select-box">
                <Database size={15} />
                <select
                  value={selectedDatasetId ? String(selectedDatasetId) : ""}
                  onChange={(e) => {
                    const newId = Number(e.target.value);
                    setSelectedDatasetId(newId);
                    navigate(`/forecast/${newId}`);
                  }}
                >
                  {datasets.map((d) => (
                    <option key={d.id} value={String(d.id)}>
                      {d.name} ({Number(d.row_count || 0).toLocaleString()} rows)
                    </option>
                  ))}
                </select>
              </div>
            </div>
          )}
        </div>

        <div className="analysis-header-main">
          <p className="eyebrow">LOOK AHEAD</p>
          <h1 className="analysis-title">What will happen next?</h1>
          <p className="analysis-intro">
            See where your numbers are heading, then test "what if" ideas before you act. No spreadsheet formulas needed.
          </p>
        </div>
      </section>

      <SimpleForecast datasetId={selectedDatasetId} onChecked={setCanForecast} />

      <div hidden={!canForecast}>
      <section className="sf-whatif-intro">
        <p className="eyebrow">TRY A "WHAT IF"</p>
        <h2>Test an idea before you act on it</h2>
        <p>
          Ask in plain English, for example "What if I raise prices by 10%?" or "What if sales drop 15% next month?". We show your
          normal forecast next to the what-if, so you can see the difference.
        </p>
      </section>

      {/* =====================================================================
          MAIN WORKSPACE LAYOUT
          ===================================================================== */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "minmax(340px, 390px) 1fr",
          gap: "24px",
          alignItems: "start",
        }}
      >
        {/* =====================================================================
            LEFT COLUMN: Conversational Chat Interface (CypherCorp Theme)
            ===================================================================== */}
        <div
          style={{
            background: "var(--surface)",
            border: "1px solid var(--border)",
            display: "flex",
            flexDirection: "column",
            height: "calc(100vh - 220px)",
            minHeight: "680px",
            position: "sticky",
            top: "20px",
          }}
        >
          {/* Chat Header */}
          <div
            style={{
              padding: "16px 18px",
              borderBottom: "1px solid var(--border)",
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              background: "var(--surface-alt)",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
              <div
                style={{
                  width: "28px",
                  height: "28px",
                  background: "var(--text)",
                  color: "#fff",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontSize: "13px",
                  fontWeight: 700,
                }}
              >
                <Bot size={16} />
              </div>
              <div>
                <p className="eyebrow" style={{ margin: 0, fontSize: "10px" }}>ASK A WHAT-IF</p>
                <strong style={{ fontSize: "13px", color: "var(--text)" }}>Your assistant</strong>
              </div>
            </div>

            <button
              onClick={handleResetChat}
              title="Start over"
              style={{
                background: "transparent",
                border: "none",
                color: "var(--muted)",
                cursor: "pointer",
                padding: "6px",
              }}
            >
              <Trash2 size={15} />
            </button>
          </div>

          {/* Chat Stream */}
          <div
            ref={chatScrollRef}
            style={{
              flex: 1,
              overflowY: "auto",
              padding: "18px",
              display: "flex",
              flexDirection: "column",
              gap: "14px",
            }}
          >
            {messages.map((msg, idx) => (
              <div
                key={idx}
                style={{
                  display: "flex",
                  flexDirection: "column",
                  alignSelf: msg.role === "user" ? "flex-end" : "flex-start",
                  maxWidth: "92%",
                }}
              >
                <div
                  style={{
                    background:
                      msg.role === "user"
                        ? "var(--text)"
                        : msg.isError
                          ? "rgba(220, 38, 38, 0.08)"
                          : "var(--surface-alt)",
                    border:
                      msg.role === "user"
                        ? "none"
                        : msg.isError
                          ? "1px solid rgba(220, 38, 38, 0.25)"
                          : "1px solid var(--border)",
                    padding: "12px 14px",
                    color: msg.role === "user" ? "#fff" : "var(--text)",
                    fontSize: "13px",
                    lineHeight: 1.5,
                  }}
                >
                  <p style={{ margin: 0 }}>
                    {msg.role === "user" ? msg.content : renderFormattedAiText(msg.content)}
                  </p>
                </div>
                <span
                  style={{
                    fontSize: "10px",
                    color: "var(--muted)",
                    marginTop: "4px",
                    alignSelf: msg.role === "user" ? "flex-end" : "flex-start",
                  }}
                >
                  {msg.timestamp}
                </span>
              </div>
            ))}

            {isAnalyzing && (
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "8px",
                  padding: "10px 14px",
                  background: "var(--surface-alt)",
                  border: "1px solid var(--border)",
                  fontSize: "12px",
                  color: "var(--muted)",
                }}
              >
                <RefreshCw size={13} className="spin-icon" style={{ animation: "spin 1.5s linear infinite" }} />
                <span>Computing multivariate dual-inference trajectories...</span>
              </div>
            )}
          </div>

          {/* Quick Prompts Tailored to Dataset */}
          <div style={{ padding: "0 14px 10px", borderTop: "1px solid var(--border)", background: "var(--surface-alt)" }}>
            <p className="eyebrow" style={{ margin: "10px 0 6px", fontSize: "10px" }}>SUGGESTED "WHAT-IF" SCENARIOS</p>
            <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
              {suggestedPrompts.slice(0, 2).map((sug, sIdx) => (
                <button
                  key={sIdx}
                  type="button"
                  onClick={() => handleSendQuery(sug)}
                  disabled={isAnalyzing}
                  style={{
                    textAlign: "left",
                    background: "var(--surface)",
                    border: "1px solid var(--border)",
                    padding: "6px 9px",
                    color: "var(--text)",
                    fontSize: "11px",
                    cursor: "pointer",
                    lineHeight: 1.3,
                  }}
                >
                  💡 {sug}
                </button>
              ))}
            </div>
          </div>

          {/* Input Box */}
          <div
            style={{
              padding: "12px 14px",
              borderTop: "1px solid var(--border)",
              background: "var(--surface)",
            }}
          >
            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleSendQuery();
              }}
              style={{ display: "flex", gap: "8px" }}
            >
              <input
                type="text"
                placeholder="What if...? (e.g. what if I raise prices by 10%)"
                value={inputValue}
                onChange={(e) => setInputValue(e.target.value)}
                disabled={isAnalyzing}
                style={{
                  flex: 1,
                  padding: "9px 12px",
                  background: "var(--surface-alt)",
                  border: "1px solid var(--border)",
                  color: "var(--text)",
                  fontSize: "12px",
                  outline: "none",
                }}
              />
              <button
                type="submit"
                className="primary-button"
                disabled={isAnalyzing || !inputValue.trim()}
                style={{
                  padding: "0 14px",
                  background: "var(--text)",
                  color: "#fff",
                  border: "none",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                }}
              >
                <Send size={14} />
              </button>
            </form>
          </div>
        </div>

        {/* =====================================================================
            RIGHT COLUMN: Multi-Modal Visualizations & Executive Strategy Hub
            ===================================================================== */}
        <div style={{ display: "flex", flexDirection: "column", gap: "24px" }}>
          {/* Data Observation Health Warning Banner */}
          {scenarioResult?.observation_health && !scenarioResult.observation_health.is_sufficient && (
            <div
              style={{
                background: "rgba(245, 158, 11, 0.12)",
                border: "1px solid rgba(245, 158, 11, 0.35)",
                padding: "12px 18px",
                borderRadius: "8px",
                display: "flex",
                alignItems: "center",
                gap: "12px",
                color: "#fef08a",
                fontSize: "13px",
              }}
            >
              <AlertTriangle size={18} style={{ color: "#f59e0b", flexShrink: 0 }} />
              <div>
                <strong style={{ color: "#f59e0b" }}>Heads up:</strong>{" "}
                {scenarioResult.observation_health.warning_message}
              </div>
            </div>
          )}

          {/* Active Scenario Card */}
          {scenarioResult && (
            <div
              style={{
                background: "var(--surface)",
                border: "1px solid var(--border)",
                padding: "18px 24px",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: "12px",
              }}
            >
              <div>
                <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
                  <p className="eyebrow" style={{ margin: 0 }}>YOUR WHAT-IF</p>
                  {pinnedScenarios.some((p) => p.scenario_name === scenarioResult.scenario_name) && (
                    <span style={{ fontSize: "11px", background: "rgba(168, 85, 247, 0.2)", color: "#c084fc", padding: "2px 8px", border: "1px solid rgba(168, 85, 247, 0.4)", borderRadius: "4px" }}>
                      📌 Pinned for Comparison
                    </span>
                  )}
                </div>
                <h2 style={{ fontSize: "18px", margin: "4px 0 4px", color: "var(--text)" }}>
                  {scenarioResult.scenario_name}
                </h2>
                {scenarioResult.scenario_formula && (
                  <span className="mono" style={{ fontSize: "11px", color: "var(--muted)", background: "var(--surface-alt)", padding: "2px 6px", border: "1px solid var(--border)" }}>
                    Formula: {scenarioResult.scenario_formula}
                  </span>
                )}
              </div>

              <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
                <button
                  className="secondary-button"
                  onClick={() => togglePinScenario(scenarioResult)}
                  style={{
                    fontSize: "12px",
                    padding: "6px 12px",
                    display: "inline-flex",
                    alignItems: "center",
                    gap: "6px",
                    borderColor: pinnedScenarios.some((p) => p.scenario_name === scenarioResult.scenario_name) ? "#a855f7" : "var(--border)",
                    color: pinnedScenarios.some((p) => p.scenario_name === scenarioResult.scenario_name) ? "#c084fc" : "var(--text)",
                  }}
                >
                  <Sliders size={13} />
                  {pinnedScenarios.some((p) => p.scenario_name === scenarioResult.scenario_name) ? "Unpin Scenario" : "Pin Scenario"}
                </button>
                <button
                  className="secondary-button"
                  onClick={() => handleExport("csv")}
                  disabled={exporting}
                  style={{ fontSize: "12px", padding: "6px 12px", display: "inline-flex", alignItems: "center", gap: "6px" }}
                >
                  <Download size={13} /> Export CSV
                </button>
                <button
                  className="secondary-button"
                  onClick={() => handleExport("xlsx")}
                  disabled={exporting}
                  style={{ fontSize: "12px", padding: "6px 12px", display: "inline-flex", alignItems: "center", gap: "6px" }}
                >
                  <FileSpreadsheet size={13} /> Export Excel
                </button>
              </div>
            </div>
          )}


          {/* Executive Business KPI Cards */}
          {scenarioResult && (
            <section className="analysis-summary-grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: "16px" }}>
              <div className="summary-card">
                <div className="summary-icon">
                  <TrendingUp size={18} />
                </div>
                <div className="summary-content">
                  <p className="eyebrow">DIFFERENCE FROM NORMAL</p>
                  <strong style={{ color: scenarioResult.metrics?.cumulative_delta >= 0 ? "var(--success)" : "#dc2626" }}>
                    {scenarioResult.metrics?.cumulative_delta >= 0 ? "+" : ""}
                    {Number(scenarioResult.metrics?.cumulative_delta || 0).toLocaleString()}
                    <small style={{ fontSize: "11px", marginLeft: "4px", opacity: 0.85 }}>
                      ({scenarioResult.metrics?.average_pct_variance >= 0 ? "+" : ""}
                      {scenarioResult.metrics?.average_pct_variance}%)
                    </small>
                  </strong>
                </div>
              </div>

              <div className="summary-card">
                <div className="summary-icon">
                  <Calendar size={18} />
                </div>
                <div className="summary-content">
                  <p className="eyebrow">BIGGEST DIFFERENCE</p>
                  <strong style={{ fontSize: "14px" }}>
                    {scenarioResult.metrics?.peak_divergence_date}
                    <small style={{ display: "block", fontSize: "11px", color: "var(--muted)", fontWeight: 400 }}>
                      Delta: {scenarioResult.metrics?.peak_divergence_delta >= 0 ? "+" : ""}
                      {scenarioResult.metrics?.peak_divergence_delta}
                    </small>
                  </strong>
                </div>
              </div>

              <div className="summary-card">
                <div className="summary-icon">
                  <CheckCircle size={18} />
                </div>
                <div className="summary-content">
                  <p className="eyebrow">HOW SURE WE ARE</p>
                  <strong style={{ fontSize: "14px", color: "var(--success)" }}>
                    An estimate, not a promise
                  </strong>
                  <small style={{ display: "block", fontSize: "11px", color: "var(--muted)", fontWeight: 400 }}>
                    Based on your past data. Real results will vary.
                  </small>
                </div>
              </div>

              <div className="summary-card">
                <div className="summary-icon">
                  <Activity size={18} />
                </div>
                <div className="summary-content">
                  <p className="eyebrow">LOOKING AHEAD</p>
                  <strong style={{ fontSize: "14px" }}>
                    {scenarioResult.forecast_horizon || 60} periods ahead
                  </strong>
                  <small style={{ display: "block", fontSize: "11px", color: "var(--muted)", fontWeight: 400 }}>
                    {scenarioResult.metrics?.model_type}
                  </small>
                </div>
              </div>
            </section>
          )}

          {/* =====================================================================
              VISUALIZATION 1: Clean Trajectory Comparison (Line Chart)
              ===================================================================== */}
          <section className="analysis-section" style={{ margin: 0 }}>
            <div className="section-heading" style={{ marginBottom: "14px" }}>
              <div>
                <p className="eyebrow">NORMAL VS YOUR WHAT-IF</p>
                <h2>
                  {scenarioResult
                    ? `Baseline vs ${scenarioResult.scenario_name}`
                    : `Historical & Future Trajectory (${targetColumn || "Target Metric"})`}
                </h2>
              </div>

              {/* Legend */}
              <div style={{ display: "flex", gap: "16px", fontSize: "11px", alignItems: "center" }}>
                <span style={{ display: "flex", alignItems: "center", gap: "6px", color: "#0284c7", fontWeight: 600 }}>
                  <span style={{ width: "12px", height: "3px", background: "#0284c7", display: "inline-block" }} />
                  Historical Actual
                </span>
                <span style={{ display: "flex", alignItems: "center", gap: "6px", color: "#6366f1", fontWeight: 600 }}>
                  <span style={{ width: "12px", height: "3px", background: "#6366f1", borderTop: "2px dotted #6366f1", display: "inline-block" }} />
                  Baseline Forecast
                </span>
                {scenarioResult && (
                  <span style={{ display: "flex", alignItems: "center", gap: "6px", color: "#d97706", fontWeight: 600 }}>
                    <span style={{ width: "12px", height: "3px", background: "#d97706", display: "inline-block" }} />
                    What-If Scenario
                  </span>
                )}
              </div>
            </div>

            <div
              style={{
                background: "var(--surface)",
                border: "1px solid var(--border)",
                borderRadius: "8px",
                padding: "20px",
              }}
            >
              <TriSeriesForecastChart
                historical={scenarioResult?.historical_points || []}
                baseline={scenarioResult?.baseline_forecast || []}
                scenario={scenarioResult?.scenario_forecast || []}
                pinned={pinnedScenarios}
                onHoverPoint={setHoveredPoint}
              />

              {/* Hover Tooltip Bar */}
              {hoveredPoint && (
                <div
                  style={{
                    marginTop: "12px",
                    fontSize: "12px",
                    color: "var(--text)",
                    background: "var(--surface-alt)",
                    padding: "8px 14px",
                    borderRadius: "6px",
                    border: "1px solid var(--border)",
                    display: "inline-flex",
                    alignItems: "center",
                    gap: "14px",
                    flexWrap: "wrap",
                  }}
                >
                  <span>
                    Date: <strong style={{ color: "var(--text)" }}>{hoveredPoint.date}</strong>
                  </span>

                  {hoveredPoint.type === "historical" ? (
                    <span>
                      Historical Actual: <strong style={{ color: "#38bdf8" }}>{hoveredPoint.value}</strong>
                    </span>
                  ) : (
                    <>
                      <span>
                        Baseline Forecast: <strong style={{ color: "#a5b4fc" }}>{hoveredPoint.baseline}</strong>
                      </span>
                      {hoveredPoint.scenario !== undefined && (
                        <span>
                          What-If Scenario: <strong style={{ color: "#fbbf24" }}>{hoveredPoint.scenario}</strong>
                        </span>
                      )}
                      {hoveredPoint.delta !== undefined && (
                        <span style={{ color: hoveredPoint.delta >= 0 ? "#34d399" : "#f87171" }}>
                          Net Impact (Δ): <strong>{hoveredPoint.delta >= 0 ? "+" : ""}{hoveredPoint.delta}</strong>
                        </span>
                      )}
                    </>
                  )}
                </div>
              )}
            </div>
          </section>

          {/* =====================================================================
              VISUALIZATION 2: Period-by-Period Net Variance Bar Chart (NEW)
              ===================================================================== */}
          {scenarioResult?.period_deltas && scenarioResult.period_deltas.length > 0 && (
            <section className="analysis-section" style={{ margin: 0 }}>
              <div className="section-heading" style={{ marginBottom: "14px" }}>
                <div>
                  <p className="eyebrow">THE DIFFERENCE, PERIOD BY PERIOD</p>
                  <h2>Gain or loss compared with normal</h2>
                </div>
                <span className="mono" style={{ fontSize: "11px", color: "var(--muted)" }}>
                  Green = Net Gain (Upside) · Red = Net Cost (Downside)
                </span>
              </div>

              <div
                style={{
                  background: "var(--surface)",
                  border: "1px solid var(--border)",
                  borderRadius: "8px",
                  padding: "20px",
                }}
              >
                <PeriodVarianceBarChart
                  deltas={scenarioResult.period_deltas}
                  onHoverBar={setHoveredBar}
                />

                {hoveredBar && (
                  <div
                    style={{
                      marginTop: "12px",
                      fontSize: "12px",
                      color: "var(--text)",
                      background: "var(--surface-alt)",
                      padding: "8px 14px",
                      borderRadius: "6px",
                      border: "1px solid var(--border)",
                      display: "inline-flex",
                      alignItems: "center",
                      gap: "14px",
                      flexWrap: "wrap",
                    }}
                  >
                    <span>Period: <strong style={{ color: "var(--text)" }}>{hoveredBar.period_label}</strong></span>
                    <span>Baseline Sum: <strong style={{ color: "var(--text)" }}>{hoveredBar.baseline_sum}</strong></span>
                    <span>Scenario Sum: <strong style={{ color: "var(--text)" }}>{hoveredBar.scenario_sum}</strong></span>
                    <span style={{ color: hoveredBar.delta >= 0 ? "var(--success)" : "#dc2626" }}>
                      Incremental Delta: <strong>{hoveredBar.delta >= 0 ? "+" : ""}{hoveredBar.delta} ({hoveredBar.pct_delta}%)</strong>
                    </span>
                  </div>
                )}
              </div>

            </section>
          )}

          {/* =====================================================================
              EXECUTIVE STRATEGY BRIEFING (Structured Component-Mapped JSON View)
              ===================================================================== */}
          {scenarioResult && (
            <section className="analysis-section" style={{ margin: 0 }}>
              <div className="section-heading" style={{ marginBottom: "14px" }}>
                <div>
                  <div style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "4px" }}>
                    <p className="eyebrow" style={{ margin: 0 }}>EXECUTIVE STRATEGY BRIEF</p>

                    {/* Verdict Badge */}
                    {scenarioResult.structured_report?.verdict && (
                      <span
                        style={{
                          fontSize: "11px",
                          fontWeight: 700,
                          padding: "3px 10px",
                          borderRadius: "4px",
                          textTransform: "uppercase",
                          background:
                            scenarioResult.structured_report.verdict === "Approve" || scenarioResult.structured_report.verdict === "Optimal"
                              ? "rgba(16, 185, 129, 0.15)"
                              : scenarioResult.structured_report.verdict === "Caution"
                              ? "rgba(245, 158, 11, 0.15)"
                              : "rgba(239, 68, 68, 0.15)",
                          color:
                            scenarioResult.structured_report.verdict === "Approve" || scenarioResult.structured_report.verdict === "Optimal"
                              ? "#10b981"
                              : scenarioResult.structured_report.verdict === "Caution"
                              ? "#f59e0b"
                              : "#ef4444",
                          border: `1px solid ${
                            scenarioResult.structured_report.verdict === "Approve" || scenarioResult.structured_report.verdict === "Optimal"
                              ? "rgba(16, 185, 129, 0.3)"
                              : scenarioResult.structured_report.verdict === "Caution"
                              ? "rgba(245, 158, 11, 0.3)"
                              : "rgba(239, 68, 68, 0.3)"
                          }`,
                          display: "inline-flex",
                          alignItems: "center",
                          gap: "5px",
                        }}
                      >
                        <Zap size={12} /> Verdict: {scenarioResult.structured_report.verdict}
                      </span>
                    )}
                  </div>
                  <h2>What this means, and what to do</h2>
                </div>
                <Sparkles size={22} style={{ color: "var(--muted)" }} />
              </div>

              {/* Structured Output Presentation */}
              <div style={{ display: "flex", flexDirection: "column", gap: "16px" }}>
                {/* 1. Executive Summary Paragraph */}
                <div
                  style={{
                    background: "var(--surface)",
                    border: "1px solid var(--border)",
                    padding: "16px 20px",
                    borderRadius: "8px",
                    borderLeft: "4px solid var(--text)",
                  }}
                >
                  <p className="eyebrow" style={{ margin: "0 0 6px", color: "var(--text)" }}>EXECUTIVE SUMMARY</p>
                  <p style={{ margin: 0, fontSize: "14px", lineHeight: "1.6", color: "var(--text)" }}>
                    {scenarioResult.structured_report?.executive_summary || scenarioResult.narrative_summary}
                  </p>
                </div>

                {/* 2. Key Drivers Pills */}
                {scenarioResult.structured_report?.key_drivers?.length > 0 && (
                  <div style={{ background: "var(--surface)", border: "1px solid var(--border)", padding: "14px 18px", borderRadius: "8px" }}>
                    <p className="eyebrow" style={{ margin: "0 0 8px", color: "var(--muted)" }}>PRIMARY SENSITIVITY DRIVERS</p>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: "8px" }}>
                      {scenarioResult.structured_report.key_drivers.map((driver, dIdx) => (
                        <span
                          key={dIdx}
                          style={{
                            fontSize: "12px",
                            fontWeight: 600,
                            padding: "4px 10px",
                            background: "var(--surface-alt)",
                            border: "1px solid var(--border)",
                            borderRadius: "4px",
                            color: "var(--text)",
                            display: "inline-flex",
                            alignItems: "center",
                            gap: "6px",
                          }}
                        >
                          <Sliders size={12} style={{ color: "var(--muted)" }} />
                          {driver}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                {/* 3. Action Steps Structured 3-Column Grid Cards */}
                {scenarioResult.structured_report?.action_steps?.length > 0 && (
                  <div>
                    <p className="eyebrow" style={{ margin: "0 0 10px", color: "var(--muted)" }}>STRATEGIC ACTION STEPS</p>
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "12px" }}>
                      {scenarioResult.structured_report.action_steps.map((step, sIdx) => (
                        <div
                          key={sIdx}
                          style={{
                            background: "var(--surface)",
                            border: "1px solid var(--border)",
                            padding: "14px 16px",
                            borderRadius: "8px",
                            display: "flex",
                            flexDirection: "column",
                            gap: "6px",
                          }}
                        >
                          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                            <span
                              style={{
                                width: "22px",
                                height: "22px",
                                borderRadius: "50%",
                                background: "var(--text)",
                                color: "#ffffff",
                                fontSize: "11px",
                                fontWeight: 700,
                                display: "flex",
                                alignItems: "center",
                                justifyContent: "center",
                              }}
                            >
                              {sIdx + 1}
                            </span>
                            <strong style={{ fontSize: "13px", color: "var(--text)" }}>{step.title}</strong>
                          </div>
                          <p style={{ margin: 0, fontSize: "12px", color: "var(--muted)", lineHeight: 1.45 }}>{step.description}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}


                {/* 4. Causality Guardrail Disclaimer Badge */}
                <div
                  style={{
                    background: "var(--surface-alt)",
                    border: "1px solid var(--border)",
                    padding: "10px 14px",
                    borderRadius: "6px",
                    display: "flex",
                    alignItems: "center",
                    gap: "10px",
                    fontSize: "11px",
                    color: "var(--muted)",
                  }}
                >
                  <ShieldAlert size={15} style={{ color: "#d97706", flexShrink: 0 }} />
                  <span>
                    <strong style={{ color: "var(--text)" }}>Causality Guardrail:</strong> {scenarioResult.structured_report?.causality_guardrail || "Projection based on historical correlational patterns, not guaranteed econometric causality."}
                  </span>
                </div>

              </div>
            </section>
          )}


          {/* =====================================================================
              TIMELINE VARIANCE COMPARISON LEDGER
              ===================================================================== */}
          {scenarioResult?.timeline_comparison && (
            <section className="analysis-section" style={{ margin: 0 }}>
              <div className="section-heading" style={{ marginBottom: "14px", display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "10px" }}>
                <div>
                  <p className="eyebrow">THE NUMBERS</p>
                  <h2>Period-by-period table</h2>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                  <span style={{ fontSize: "12px", color: "var(--muted)", fontWeight: 500 }}>
                    {scenarioResult.timeline_comparison.length} Forecast Steps
                  </span>
                  <span
                    className={scenarioResult.metrics?.cumulative_delta >= 0 ? "pill-delta-pos" : "pill-delta-neg"}
                    style={{ fontSize: "12px" }}
                  >
                    Net Δ: {scenarioResult.metrics?.cumulative_delta >= 0 ? "+" : ""}{Number(scenarioResult.metrics?.cumulative_delta || 0).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                  </span>
                </div>
              </div>

              <div className="modern-table-card">
                <div className="modern-table-wrapper" style={{ maxHeight: "360px" }}>
                  <table className="modern-data-table">
                    <thead>
                      <tr>
                        <th style={{ width: "60px", textAlign: "center" }}>#</th>
                        <th style={{ minWidth: "140px" }}>Forecast Date</th>
                        <th style={{ minWidth: "120px", textAlign: "right" }}>Baseline Forecast</th>
                        <th style={{ minWidth: "130px", textAlign: "right" }}>Scenario Simulation</th>
                        <th style={{ minWidth: "130px", textAlign: "right" }}>Net Delta (Δ)</th>
                        <th style={{ minWidth: "120px", textAlign: "right" }}>Variance (%)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {scenarioResult.timeline_comparison.map((row, idx) => {
                        const baseVal = Number(row.baseline || 0);
                        const scenVal = Number(row.scenario || 0);
                        const deltaVal = Number(row.delta || 0);
                        const pctVal = Number(row.pct_delta || 0);

                        return (
                          <tr key={idx}>
                            <td className="cell-index">{idx + 1}</td>
                            <td>
                              <span className="pill-date">
                                <Calendar size={12} style={{ color: "var(--muted)", flexShrink: 0 }} />
                                {row.date}
                              </span>
                            </td>
                            <td className="cell-numeric">
                              <span style={{ color: "var(--text)", fontWeight: 500 }}>
                                {baseVal.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                              </span>
                            </td>
                            <td className="cell-numeric">
                              <span className="pill-scenario-val">
                                {scenVal.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                              </span>
                            </td>
                            <td className="cell-numeric">
                              <span
                                className={
                                  deltaVal > 0.0001
                                    ? "pill-delta-pos"
                                    : deltaVal < -0.0001
                                    ? "pill-delta-neg"
                                    : "pill-delta-zero"
                                }
                              >
                                {deltaVal > 0.0001 ? "+" : ""}
                                {deltaVal.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                              </span>
                            </td>
                            <td className="cell-numeric">
                              <span
                                style={{
                                  display: "inline-flex",
                                  alignItems: "center",
                                  gap: "3px",
                                  fontWeight: 600,
                                  fontSize: "12px",
                                  color: pctVal > 0.0001 ? "#059669" : pctVal < -0.0001 ? "#dc2626" : "var(--muted)",
                                }}
                              >
                                {pctVal > 0.0001 ? "↑ +" : pctVal < -0.0001 ? "↓ " : "• "}
                                {pctVal.toFixed(2)}%
                              </span>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>
          )}
        </div>
      </div>
      </div>
    </main>
  );
}

// =====================================================================
// CHART 1: Ultra-Clean Line Visualizer
// =====================================================================
function TriSeriesForecastChart({ historical = [], baseline = [], scenario = [], pinned = [], onHoverPoint }) {
  const width = 860;
  const height = 280;
  const padding = { top: 25, right: 30, bottom: 40, left: 60 };

  const pinnedValues = pinned.flatMap((p) => (p.scenario_forecast || []).map((s) => s.predicted));

  const allVals = [
    ...historical.map((h) => h.value),
    ...baseline.map((b) => b.predicted),
    ...baseline.map((b) => b.lower_bound),
    ...baseline.map((b) => b.upper_bound),
    ...scenario.map((s) => s.predicted),
    ...pinnedValues,
  ].filter((v) => v !== undefined && v !== null && !isNaN(v));

  if (allVals.length === 0) {
    return (
      <div
        style={{
          height: "200px",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          color: "#94a3b8",
          fontSize: "13px",
        }}
      >
        Ask a what-if question in the analyst panel to simulate dual trajectories.
      </div>
    );
  }

  const minVal = Math.min(...allVals);
  const maxVal = Math.max(...allVals);
  const range = maxVal - minVal || 1;

  const totalPoints = historical.length + Math.max(baseline.length, scenario.length);
  const chartW = width - padding.left - padding.right;
  const chartH = height - padding.top - padding.bottom;

  const getX = (idx) => padding.left + (idx / (totalPoints - 1 || 1)) * chartW;
  const getY = (val) => padding.top + chartH - ((val - minVal) / range) * chartH;

  // Historical Path
  const histPath = historical
    .map((h, i) => `${i === 0 ? "M" : "L"} ${getX(i)} ${getY(h.value)}`)
    .join(" ");

  const lastHistIdx = historical.length - 1;
  const lastHistVal = historical[lastHistIdx]?.value || 0;

  // Baseline Forecast Path
  const baseCoords = [
    { x: getX(lastHistIdx), y: getY(lastHistVal) },
    ...baseline.map((b, i) => ({
      x: getX(historical.length + i),
      y: getY(b.predicted),
    })),
  ];
  const basePath = baseCoords.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x} ${p.y}`).join(" ");

  // Scenario Forecast Path
  const scenCoords = [
    { x: getX(lastHistIdx), y: getY(lastHistVal) },
    ...scenario.map((s, i) => ({
      x: getX(historical.length + i),
      y: getY(s.predicted),
    })),
  ];
  const scenPath = scenCoords.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x} ${p.y}`).join(" ");

  // Pinned Scenario Paths
  const pinnedColors = ["#a855f7", "#10b981", "#ec4899"];
  const pinnedPaths = pinned.map((pinItem, pIdx) => {
    const coords = [
      { x: getX(lastHistIdx), y: getY(lastHistVal) },
      ...(pinItem.scenario_forecast || []).map((s, i) => ({
        x: getX(historical.length + i),
        y: getY(s.predicted),
      })),
    ];
    return {
      name: pinItem.scenario_name,
      color: pinnedColors[pIdx % pinnedColors.length],
      path: coords.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x} ${p.y}`).join(" "),
    };
  });


  // Shaded Confidence Band for Baseline
  const upperCoords = baseline.map((b, i) => ({
    x: getX(historical.length + i),
    y: getY(b.upper_bound),
  }));
  const lowerCoords = baseline.map((b, i) => ({
    x: getX(historical.length + i),
    y: getY(b.lower_bound),
  }));
  lowerCoords.reverse();

  const bandPoints = [...upperCoords, ...lowerCoords].map((p) => `${p.x},${p.y}`).join(" ");

  // Intelligent dot-sampling: if dataset has > 40 points, do not draw every circle
  const shouldRenderDenseDots = historical.length <= 40;
  const sampleStep = Math.max(1, Math.floor(historical.length / 25));

  return (
    <div style={{ width: "100%", overflowX: "auto" }}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", height: "auto", minWidth: "680px", display: "block" }}
      >
        {/* Horizontal Grid lines */}
        {[0, 0.25, 0.5, 0.75, 1].map((pct) => {
          const yPos = padding.top + chartH * pct;
          const valLabel = (maxVal - pct * range).toFixed(1);
          return (
            <g key={pct}>
              <line
                x1={padding.left}
                y1={yPos}
                x2={width - padding.right}
                y2={yPos}
                stroke="rgba(255,255,255,0.06)"
                strokeDasharray="4 4"
              />
              <text
                x={padding.left - 8}
                y={yPos + 4}
                fill="#64748b"
                fontSize="10"
                textAnchor="end"
                fontFamily="monospace"
              >
                {valLabel}
              </text>
            </g>
          );
        })}

        {/* Shaded Confidence Band */}
        {bandPoints && <polygon points={bandPoints} fill="rgba(99, 102, 241, 0.15)" stroke="none" />}

        {/* Historical Solid Line */}
        <path d={histPath} fill="none" stroke="#38bdf8" strokeWidth="2" strokeLinecap="round" />

        {/* Baseline Dotted Line */}
        <path d={basePath} fill="none" stroke="#818cf8" strokeWidth="2" strokeDasharray="4 4" strokeLinecap="round" />

        {/* Scenario Glowing Line */}
        {scenario.length > 0 && (
          <path
            d={scenPath}
            fill="none"
            stroke="#f59e0b"
            strokeWidth="2.5"
            strokeLinecap="round"
          />
        )}

        {/* Pinned Scenario Comparison Lines */}
        {pinnedPaths.map((pinLine, pIdx) => (
          <path
            key={pIdx}
            d={pinLine.path}
            fill="none"
            stroke={pinLine.color}
            strokeWidth="2"
            strokeDasharray="6 3"
            strokeLinecap="round"
          />
        ))}


        {/* Divergence Boundary Vertical Marker */}
        {lastHistIdx >= 0 && (
          <line
            x1={getX(lastHistIdx)}
            y1={padding.top}
            x2={getX(lastHistIdx)}
            y2={height - padding.bottom}
            stroke="#6366f1"
            strokeWidth="1.5"
            strokeDasharray="3 3"
          />
        )}

        {/* Sampled Interactive Dots on Historical line */}
        {historical.map((h, i) => {
          if (!shouldRenderDenseDots && i % sampleStep !== 0 && i !== lastHistIdx) return null;
          return (
            <circle
              key={`h-${i}`}
              cx={getX(i)}
              cy={getY(h.value)}
              r={shouldRenderDenseDots ? 2.5 : 2}
              fill="#38bdf8"
              style={{ cursor: "pointer" }}
              onMouseEnter={() =>
                onHoverPoint &&
                onHoverPoint({
                  type: "historical",
                  date: h.date,
                  value: h.value,
                })
              }
            />
          );
        })}

        {/* Future Baseline & Scenario Dots */}
        {baseline.map((b, i) => {
          const s = scenario[i];
          const delta = s ? Math.round((s.predicted - b.predicted) * 100) / 100 : 0;
          return (
            <g key={`fut-${i}`}>
              <circle
                cx={getX(historical.length + i)}
                cy={getY(b.predicted)}
                r="3"
                fill="#818cf8"
                style={{ cursor: "pointer" }}
                onMouseEnter={() =>
                  onHoverPoint &&
                  onHoverPoint({
                    type: "future",
                    date: b.date,
                    baseline: b.predicted,
                    scenario: s?.predicted,
                    delta,
                  })
                }
              />
              {s && (
                <circle
                  cx={getX(historical.length + i)}
                  cy={getY(s.predicted)}
                  r="3.5"
                  fill="#f59e0b"
                  style={{ cursor: "pointer" }}
                  onMouseEnter={() =>
                    onHoverPoint &&
                    onHoverPoint({
                      type: "future",
                      date: b.date,
                      baseline: b.predicted,
                      scenario: s.predicted,
                      delta,
                    })
                  }
                />
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

// =====================================================================
// CHART 2: Period-by-Period Net Variance Bar Chart (NEW)
// =====================================================================
function PeriodVarianceBarChart({ deltas = [], onHoverBar }) {
  const width = 860;
  const height = 180;
  const padding = { top: 20, right: 30, bottom: 35, left: 60 };

  const allDeltas = deltas.map((d) => d.delta);
  if (allDeltas.length === 0) return null;

  const maxAbs = Math.max(...allDeltas.map(Math.abs), 1);
  const chartW = width - padding.left - padding.right;
  const chartH = height - padding.top - padding.bottom;
  const zeroY = padding.top + chartH / 2;

  const barWidth = Math.max(8, Math.min(36, (chartW / deltas.length) * 0.65));
  const slotWidth = chartW / deltas.length;

  return (
    <div style={{ width: "100%", overflowX: "auto" }}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", height: "auto", minWidth: "680px", display: "block" }}
      >
        {/* Zero Baseline Axis */}
        <line
          x1={padding.left}
          y1={zeroY}
          x2={width - padding.right}
          y2={zeroY}
          stroke="rgba(255, 255, 255, 0.25)"
          strokeWidth="1.5"
        />

        {/* Top/Bottom Max Reference Labels */}
        <text x={padding.left - 8} y={padding.top + 10} fill="#34d399" fontSize="10" textAnchor="end" fontFamily="monospace">
          +{maxAbs.toFixed(1)}
        </text>
        <text x={padding.left - 8} y={zeroY + 3} fill="#64748b" fontSize="10" textAnchor="end" fontFamily="monospace">
          0
        </text>
        <text x={padding.left - 8} y={height - padding.bottom - 4} fill="#f87171" fontSize="10" textAnchor="end" fontFamily="monospace">
          -{maxAbs.toFixed(1)}
        </text>

        {/* Bars */}
        {deltas.map((item, idx) => {
          const barHeight = (Math.abs(item.delta) / maxAbs) * (chartH / 2);
          const isPositive = item.delta >= 0;
          const xPos = padding.left + idx * slotWidth + (slotWidth - barWidth) / 2;
          const yPos = isPositive ? zeroY - barHeight : zeroY;
          const color = isPositive ? "#10b981" : "#ef4444";

          return (
            <g key={idx}>
              <rect
                x={xPos}
                y={yPos}
                width={barWidth}
                height={Math.max(2, barHeight)}
                fill={color}
                rx="2"
                style={{ cursor: "pointer", transition: "opacity 0.15s" }}
                onMouseEnter={() => onHoverBar && onHoverBar(item)}
              />
              {/* Date label */}
              {idx % Math.max(1, Math.floor(deltas.length / 8)) === 0 && (
                <text
                  x={xPos + barWidth / 2}
                  y={height - 12}
                  fill="#64748b"
                  fontSize="9"
                  textAnchor="middle"
                  fontFamily="monospace"
                >
                  {item.start_date.slice(5)}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}
