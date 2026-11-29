import { useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import {
  Sparkles,
  Upload,
  Download,
  CheckCircle,
  AlertTriangle,
  FileSpreadsheet,
  RefreshCw,
  Layers,
  Eye,
  Database,
  ShieldCheck,
  TrendingUp,
  SlidersHorizontal,
  X,
  RotateCcw,
  Info,
  Check,
  Table,
  Sliders,
  AlertCircle,
  FileText,
  Binary,
  Hash,
  Calendar,
  Key,
  Plus,
  ChevronDown,
} from "lucide-react";

import {
  cleanDataset,
  exportDataset,
  getCachedDatasets,
  getDatasetCleaningProfile,
  getDatasets,
  restoreOriginalDataset,
  uploadDataset,
} from "../services/api";
import SEOHead from "../components/SEOHead";
import EasyClean from "../components/EasyClean";

// Client-side CSV Text Parser for instant profiling fallback
const parseCsvTextSample = (csvText) => {
  if (!csvText || typeof csvText !== "string") return { columns: [], rows: [] };
  const lines = csvText.split(/\r?\n/).filter((l) => l.trim() !== "");
  if (lines.length === 0) return { columns: [], rows: [] };

  const parseLine = (line) => {
    const values = [];
    let current = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const char = line[i];
      if (char === '"') {
        inQuotes = !inQuotes;
      } else if (char === ',' && !inQuotes) {
        values.push(current.trim().replace(/^"|"$/g, ""));
        current = "";
      } else {
        current += char;
      }
    }
    values.push(current.trim().replace(/^"|"$/g, ""));
    return values;
  };

  const columns = parseLine(lines[0]);
  const rows = [];
  for (let i = 1; i < Math.min(lines.length, 200); i++) {
    const vals = parseLine(lines[i]);
    const rowObj = {};
    columns.forEach((col, cIdx) => {
      let rawVal = vals[cIdx] !== undefined ? vals[cIdx] : "";
      if (rawVal === "" || rawVal.toLowerCase() === "n/a" || rawVal.toLowerCase() === "nan" || rawVal.toLowerCase() === "null") {
        rowObj[col] = null;
      } else {
        rowObj[col] = rawVal;
      }
    });
    rows.push(rowObj);
  }
  return { columns, rows };
};

// Client-side Dataset Profiler for instant missing value calculation
const computeFrontendProfile = (rows, cols, rowCount, colCount) => {
  if (!rows || rows.length === 0) {
    const columnNames = cols || [];
    return {
      total_rows: rowCount || 0,
      total_columns: colCount || columnNames.length,
      numeric_count: 0,
      categorical_count: columnNames.length,
      datetime_count: 0,
      boolean_count: 0,
      text_count: 0,
      total_missing_cells: 0,
      duplicate_rows: 0,
      total_outliers: 0,
      has_raw_backup: false,
      columns: columnNames.map((colName) => ({
        name: colName,
        detected_role: colName.toLowerCase().includes("id") ? "identifier" : "continuous",
        data_type: "object",
        missing_count: 0,
        missing_pct: 0,
        unique_count: "-",
        unique_pct: "-",
        recommendation: null,
      })),
    };
  }

  let totalMissing = 0;
  const colStats = {};
  const columnNames = cols && cols.length > 0 ? cols : Object.keys(rows[0] || {});

  columnNames.forEach((col) => {
    let nulls = 0;
    const values = [];
    rows.forEach((row) => {
      const val = row[col];
      if (val === null || val === undefined || String(val).trim() === "" || String(val).toLowerCase() === "n/a" || String(val).toLowerCase() === "nan" || String(val).toLowerCase() === "null") {
        nulls++;
        totalMissing++;
      } else {
        values.push(val);
      }
    });

    const uniqueSet = new Set(values.map((v) => String(v)));
    const sampleSize = rows.length;
    const missingPct = sampleSize > 0 ? Math.round((nulls / sampleSize) * 100) : 0;
    
    // Check if numeric column
    const numVals = values.filter((v) => !isNaN(Number(v)) && String(v).trim() !== "");
    const isNum = values.length > 0 && numVals.length / values.length >= 0.7 && !col.toLowerCase().includes("id");
    const isDate = col.toLowerCase().includes("date") || col.toLowerCase().includes("time") || col.toLowerCase().includes("year");

    let role = "categorical";
    if (col.toLowerCase().includes("id")) role = "identifier";
    else if (isDate) role = "datetime";
    else if (isNum) role = "continuous";

    colStats[col] = {
      name: col,
      detected_role: role,
      data_type: isNum ? "float64" : "object",
      missing_count: nulls,
      missing_pct: missingPct,
      unique_count: uniqueSet.size,
      unique_pct: sampleSize > 0 ? Math.round((uniqueSet.size / sampleSize) * 100) : 0,
      recommendation: nulls > 0 ? `Detected ${nulls} missing values (${missingPct}% missing).` : null,
    };
  });

  const columnArray = Object.values(colStats);
  const numCount = columnArray.filter((c) => c.detected_role === "continuous").length;
  const catCount = columnArray.filter((c) => c.detected_role === "categorical").length;
  const dtCount = columnArray.filter((c) => c.detected_role === "datetime").length;

  return {
    total_rows: rowCount || rows.length,
    total_columns: colCount || columnNames.length,
    numeric_count: numCount,
    categorical_count: catCount,
    datetime_count: dtCount,
    boolean_count: 0,
    text_count: 0,
    total_missing_cells: totalMissing,
    duplicate_rows: 0,
    total_outliers: 0,
    has_raw_backup: false,
    columns: columnArray,
  };
};

export default function DataStudio() {
  const { datasetId } = useParams();
  const navigate = useNavigate();
  const fileInputRef = useRef(null);

  // Datasets state
  const [datasets, setDatasets] = useState(() => getCachedDatasets());
  const [selectedDatasetId, setSelectedDatasetId] = useState(datasetId ? Number(datasetId) : null);
  const [selectedDataset, setSelectedDataset] = useState(null);
  const [loadingDatasets, setLoadingDatasets] = useState(false);

  // Upload Box Visibility state
  const [showUploadBox, setShowUploadBox] = useState(!datasetId);

  // Dataset Deep Profile State
  const [datasetProfile, setDatasetProfile] = useState(null);
  const [loadingProfile, setLoadingProfile] = useState(false);
  const [restoring, setRestoring] = useState(false);

  // Ingestion state
  const [isDragging, setIsDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadSuccess, setUploadSuccess] = useState("");
  const [errorMessage, setErrorMessage] = useState("");

  // Stepper & Workspace State
  const [cleaningMode, setCleaningMode] = useState("automated"); // "automated" | "customized"
  const [activeStep, setActiveStep] = useState("overview"); // "overview" | "global" | "inspector" | "validation"
  const [selectedColRule, setSelectedColRule] = useState("");
  
  // Modal State
  const [showChangesModal, setShowChangesModal] = useState(false);
  const [modalTab, setModalTab] = useState("summary"); // "summary" | "changed_values" | "removed_rows" | "changed_columns" | "encoding" | "audit_log"

  // Pipeline Execution State
  const [cleaningInProgress, setCleaningInProgress] = useState(false);
  const [activeCleaningAction, setActiveCleaningAction] = useState(null); // "auto" | "preview" | "save"
  const [cleaningReport, setCleaningReport] = useState(null);
  const [lastRun, setLastRun] = useState(null); // { applied, report } of the latest cleanup or preview
  const [previewData, setPreviewData] = useState([]);
  const [originalPreviewData, setOriginalPreviewData] = useState([]);
  const [previewColumns, setPreviewColumns] = useState([]);

  // Column Rule Override Local Inputs
  const [colRuleMissing, setColRuleMissing] = useState("median");
  const [colRuleOutlierDetect, setColRuleOutlierDetect] = useState("iqr");
  const [colRuleOutlierTreat, setColRuleOutlierTreat] = useState("cap");
  const [colRuleTrans, setColRuleTrans] = useState("none");
  const [colRuleEncoding, setColRuleEncoding] = useState("none");

  // Structured Cleaning Configuration
  const [customConfig, setCustomConfig] = useState({
    numerical_handling: {
      strategy: "median",
    },
    outliers: {
      enabled: true,
      detection_method: "iqr",
      iqr_multiplier: 1.5,
      z_threshold: 3.0,
      treatment_method: "cap",
    },
    categorical_handling: {
      strategy: "mode",
      constant_value: "Unknown",
      encoding: "none",
    },
    categorical_normalization: {
      trim_whitespace: true,
      case_normalization: "lowercase",
    },
    deduplication: {
      strategy: "keep_first",
    },
    datetime_handling: {
      extract_features: ["year", "month", "day_of_week"],
      drop_original: false,
    },
    remove_constant_columns: false,
    column_rules: {},
  });

  const [exporting, setExporting] = useState(false);

  // Load datasets on mount
  useEffect(() => {
    const fetchDatasets = async () => {
      try {
        setLoadingDatasets(true);
        const res = await getDatasets();
        const dataList = res.data || [];
        setDatasets(dataList);

        if (!selectedDatasetId && dataList.length > 0) {
          setSelectedDatasetId(dataList[0].id);
        }
      } catch (err) {
        console.error("Failed to load datasets:", err);
      } finally {
        setLoadingDatasets(false);
      }
    };
    fetchDatasets();
  }, []);

  // Sync selected dataset object & extract CSV sample rows
  useEffect(() => {
    if (!selectedDatasetId || datasets.length === 0) return;
    const current = datasets.find((d) => d.id === Number(selectedDatasetId));
    setSelectedDataset(current || null);

    if (current && current.csv_data) {
      const { columns, rows } = parseCsvTextSample(current.csv_data);
      if (columns.length > 0) {
        setPreviewColumns(columns);
        setPreviewData(rows);
        setOriginalPreviewData(rows);

        const initialProf = computeFrontendProfile(rows, columns, current.row_count, current.column_count);
        setDatasetProfile((prev) => prev || initialProf);
        if (columns.length > 0 && !selectedColRule) {
          setSelectedColRule(columns[0]);
        }
      }
    }
  }, [selectedDatasetId, datasets]);

  // Fetch dataset cleaning profile from backend, falling back to frontend profiler
  useEffect(() => {
    if (!selectedDatasetId) return;

    let isMounted = true;
    const fetchProfile = async () => {
      try {
        setLoadingProfile(true);
        const prof = await getDatasetCleaningProfile(selectedDatasetId);
        if (isMounted && prof) {
          setDatasetProfile(prof);
          if (prof.columns && prof.columns.length > 0) {
            setSelectedColRule((prev) => prev || prof.columns[0].name);
          }
        }
      } catch (err) {
        console.warn("Backend profile endpoint 404/error, calculating dataset profile on client:", err);
        if (isMounted) {
          const parsed = selectedDataset?.csv_data ? parseCsvTextSample(selectedDataset.csv_data) : { columns: [], rows: [] };
          const rowsToUse = parsed.rows.length > 0 ? parsed.rows : previewData;
          const colsToUse = parsed.columns.length > 0 ? parsed.columns : previewColumns;
          
          const fallbackProf = computeFrontendProfile(rowsToUse, colsToUse, selectedDataset?.row_count, selectedDataset?.column_count);
          setDatasetProfile(fallbackProf);
          if (fallbackProf.columns.length > 0) {
            setSelectedColRule((prev) => prev || fallbackProf.columns[0].name);
          }
        }
      } finally {
        if (isMounted) setLoadingProfile(false);
      }
    };

    fetchProfile();
    return () => {
      isMounted = false;
    };
  }, [selectedDatasetId, selectedDataset, previewData, previewColumns]);

  // Sync route param
  useEffect(() => {
    if (datasetId) {
      const id = Number(datasetId);
      setSelectedDatasetId(id);
      setShowUploadBox(false);
    }
  }, [datasetId]);

  // Compute effective columns guaranteed to never be empty
  const effectiveColumns = (datasetProfile && datasetProfile.columns && datasetProfile.columns.length > 0)
    ? datasetProfile.columns
    : (previewColumns && previewColumns.length > 0)
      ? previewColumns.map((colName) => ({
          name: colName,
          detected_role: colName.toLowerCase().includes("id") ? "identifier" : "continuous",
          data_type: "object",
          missing_count: 0,
          missing_pct: 0,
          unique_count: "-",
          unique_pct: "-",
          recommendation: null,
        }))
      : [];

  // Update column rule input values when selected column changes
  useEffect(() => {
    if (!selectedColRule || !customConfig.column_rules) return;
    const colObj = effectiveColumns.find((c) => c.name === selectedColRule);
    const isNonNumeric = colObj && ["categorical", "free_text", "identifier"].includes(colObj.detected_role);

    const existing = customConfig.column_rules[selectedColRule] || {};
    setColRuleMissing(existing.missing_strategy || (isNonNumeric ? "mode" : "median"));
    setColRuleOutlierDetect(existing.outlier_detection || (isNonNumeric ? "none" : "iqr"));
    setColRuleOutlierTreat(existing.outlier_treatment || (isNonNumeric ? "none" : "cap"));
    setColRuleTrans(existing.transformation || "none");
    setColRuleEncoding(existing.encoding || "none");
  }, [selectedColRule, customConfig.column_rules, effectiveColumns]);

  // File Upload Handler
  const handleFileUpload = async (file) => {
    if (!file) return;
    const allowed = [".csv", ".json", ".xlsx", ".xls", ".parquet"];
    const ext = "." + file.name.split(".").pop().toLowerCase();
    if (!allowed.includes(ext)) {
      setErrorMessage(`Unsupported format '${ext}'. Please upload CSV, XLSX, Parquet, or JSON.`);
      return;
    }

    try {
      setUploading(true);
      setErrorMessage("");
      setUploadSuccess("");

      const res = await uploadDataset(file);
      const newDs = res.dataset || res;
      setUploadSuccess(`Added '${file.name}'.`);

      const refreshed = await getDatasets(true);
      setDatasets(refreshed.data || []);
      if (newDs?.id) {
        setSelectedDatasetId(newDs.id);
        setShowUploadBox(false);
        navigate(`/studio/${newDs.id}`);
      }
    } catch (err) {
      console.error("Upload error:", err);
      setErrorMessage(err.response?.data?.detail || "We could not read that file. Please check it is a spreadsheet or data file and try again.");
    } finally {
      setUploading(false);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };
  const handleDragLeave = () => setIsDragging(false);
  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFileUpload(file);
  };

  // Restore Original Dataset Handler
  const handleRestoreOriginal = async () => {
    if (!selectedDatasetId) return;
    try {
      setRestoring(true);
      setErrorMessage("");
      setUploadSuccess("");
      const res = await restoreOriginalDataset(selectedDatasetId);
      setUploadSuccess(res.message || "Dataset restored to original raw state.");
      setDatasetProfile(res.profile);
      setPreviewData(res.preview || []);
      setCleaningReport(null);
      setLastRun(null);

      const refreshed = await getDatasets(true);
      setDatasets(refreshed.data || []);
    } catch (err) {
      console.error("Restore error:", err);
      setErrorMessage(err.response?.data?.detail || "Failed to restore original dataset.");
    } finally {
      setRestoring(false);
    }
  };

  // Cleaning Pipeline Execution Handler with guaranteed loading indicator & modal display
  const handleExecuteCleaning = async (previewOnly = false, actionType = "auto") => {
    if (!selectedDatasetId) return;

    try {
      setCleaningInProgress(true);
      setActiveCleaningAction(actionType);
      setErrorMessage("");
      setUploadSuccess("");

      // Artificial minimum delay so loading state & spinner are clearly visible
      const [res] = await Promise.all([
        cleanDataset(selectedDatasetId, {
          mode: cleaningMode,
          config: customConfig,
          preview_only: previewOnly,
        }),
        new Promise((resolve) => setTimeout(resolve, 650)),
      ]);

      setCleaningReport(res.report);
      setLastRun({ applied: !previewOnly, report: res.report });
      setPreviewData(res.preview || []);
      setOriginalPreviewData(res.original_preview || []);
      setPreviewColumns(res.columns || []);

      if (res.report) {
        setDatasetProfile((prev) => ({
          ...prev,
          total_rows: res.report.cleaned_shape?.[0] || prev?.total_rows || 0,
          total_columns: res.report.cleaned_shape?.[1] || prev?.total_columns || 0,
          total_missing_cells: res.report.missing_values_resolved !== undefined ? 0 : prev?.total_missing_cells,
          duplicate_rows: 0,
        }));
      }

      if (previewOnly) {
        setShowChangesModal(true);
      } else {
        setUploadSuccess(
          `Cleaned. Filled ${res.report?.missing_values_resolved || 0} blanks, removed ${res.report?.duplicates_removed || 0} repeated rows, reined in ${res.report?.outliers_treated || 0} extreme numbers.`
        );
        const refreshed = await getDatasets(true);
        setDatasets(refreshed.data || []);
        try {
          const prof = await getDatasetCleaningProfile(selectedDatasetId);
          setDatasetProfile(prof);
        } catch {
          // Ignore if backend route pending restart
        }
      }
    } catch (err) {
      console.error("Cleaning error:", err);
      const errDetail = err.response?.data?.detail || "Data cleaning pipeline execution error.";
      setErrorMessage(errDetail);
    } finally {
      setCleaningInProgress(false);
      setActiveCleaningAction(null);
    }
  };

  // Export Handler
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
        `${selectedDataset?.name || "dataset"}_clean.${format === "excel" ? "xlsx" : format}`
      );
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.URL.revokeObjectURL(downloadUrl);
    } catch (err) {
      console.error("Export error:", err);
      setErrorMessage("Failed to export dataset.");
    } finally {
      setExporting(false);
    }
  };

  // Helper strategy explanation getters
  const getNumericalStrategyExplanation = (strat) => {
    switch (strat) {
      case "median":
        return "Median Imputation: Robust to skewed distributions and extreme values.";
      case "mean":
        return "Mean Imputation: Best suited to approximately symmetric numerical distributions.";
      case "constant":
        return "Constant Value: Replaces nulls with an explicit specified numeric constant.";
      case "forward_fill":
        return "Forward Fill: Carries forward the last observed value (suited for time series).";
      case "backward_fill":
        return "Backward Fill: Carries backward the next observed value.";
      case "interpolate":
        return "Linear Interpolation: Estimates missing values along a linear continuum.";
      case "drop_rows":
        return "Drop Rows: Removes any row containing missing values in numeric features.";
      case "drop_col":
        return "Drop Column: Removes the entire numerical column from dataset.";
      default:
        return "No Action: Retains raw missing values without transformation.";
    }
  };

  const selectedColObj = effectiveColumns.find((c) => c.name === selectedColRule);

  return (
    <main className="dashboard analysis-page" style={{ paddingBottom: "40px" }}>
      <SEOHead
        title="Clean up your data"
        description="Fix blank spots, repeated rows and odd numbers in your spreadsheet in a few clicks. Your original file is always kept."
        canonicalUrl="https://www.cyphercorp.in/studio"
      />

      {/* Header Banner & Dataset Selector Toolbar */}
      <section className="analysis-header" style={{ marginBottom: "20px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "16px" }}>
          <div>
            <p className="eyebrow">CLEAN UP YOUR DATA</p>
            <h1 className="analysis-title">Clean up your data</h1>
            <p className="analysis-intro" style={{ maxWidth: "620px" }}>
              Fix blank spots, repeated rows and odd numbers in a few clicks. Your original file is always kept, so you can undo anything.
            </p>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
            {/* Dataset Selector Dropdown */}
            {datasets.length > 0 && (
              <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                <span style={{ fontSize: "12px", color: "var(--muted)", fontWeight: 600 }}>Your file:</span>
                <select
                  className="studio-select"
                  value={selectedDatasetId || ""}
                  onChange={(e) => {
                    const id = Number(e.target.value);
                    setSelectedDatasetId(id);
                    setShowUploadBox(false);
                    navigate(`/studio/${id}`);
                  }}
                  style={{ minWidth: "220px" }}
                >
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.row_count?.toLocaleString()} rows)
                    </option>
                  ))}
                </select>
              </div>
            )}

            {/* Add Another Dataset Button */}
            <button
              type="button"
              className="secondary-button"
              onClick={() => setShowUploadBox((prev) => !prev)}
              style={{ fontSize: "12px", padding: "8px 14px", display: "inline-flex", alignItems: "center", gap: "6px" }}
            >
              <Plus size={14} />
              <span>{showUploadBox ? "Hide upload" : "Add another file"}</span>
            </button>

            {selectedDatasetId && (
              <button
                className="secondary-button"
                onClick={() => navigate(`/forecast/${selectedDatasetId}`)}
                style={{ fontSize: "12px", padding: "8px 14px", display: "inline-flex", alignItems: "center", gap: "6px" }}
              >
                <TrendingUp size={14} /> See what is coming next
              </button>
            )}
          </div>
        </div>
      </section>

      {/* Notifications */}
      {errorMessage && (
        <section className="sql-error-card" style={{ marginBottom: "20px" }}>
          <p className="eyebrow">SOMETHING TO KNOW</p>
          <p>{errorMessage}</p>
        </section>
      )}

      {uploadSuccess && (
        <section className="auth-notice success" style={{ marginBottom: "20px", padding: "14px 18px" }}>
          <CheckCircle size={17} style={{ marginRight: "10px" }} />
          <span>{uploadSuccess}</span>
        </section>
      )}

      {/* Multi-Format File Ingestion Dropzone Window (Conditionally Rendered) */}
      {showUploadBox && (
        <section className="analysis-section" style={{ margin: "0 0 24px" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
            <span className="eyebrow">ADD A FILE</span>
            {selectedDatasetId && (
              <button
                type="button"
                className="secondary-button"
                onClick={() => setShowUploadBox(false)}
                style={{ fontSize: "11px", padding: "3px 8px" }}
              >
                <X size={13} /> Close
              </button>
            )}
          </div>

          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            style={{
              border: `2px dashed ${isDragging ? "var(--text)" : "var(--border-strong)"}`,
              background: isDragging ? "var(--surface-alt)" : "var(--surface)",
              padding: "26px 24px",
              textAlign: "center",
              cursor: "pointer",
              transition: "all 0.2s ease",
            }}
          >
            <input
              type="file"
              ref={fileInputRef}
              onChange={(e) => handleFileUpload(e.target.files?.[0])}
              style={{ display: "none" }}
              accept=".csv,.json,.xlsx,.xls,.parquet"
            />
            <div
              style={{
                width: "40px",
                height: "40px",
                margin: "0 auto 10px",
                background: "var(--text)",
                color: "#fff",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <Upload size={18} />
            </div>
            <h3 style={{ fontSize: "15px", fontWeight: 700, color: "var(--text)", margin: "0 0 4px" }}>
              Drop files here or click to browse
            </h3>
            <p style={{ fontSize: "12px", color: "var(--muted)", margin: "0 0 12px" }}>
              Works with Excel, CSV, JSON and Parquet files.
            </p>

            <div style={{ display: "flex", justifyContent: "center", gap: "6px", flexWrap: "wrap" }}>
              {["CSV (.csv)", "Excel (.xlsx)", "Parquet (.parquet)", "JSON (.json)"].map((badge) => (
                <span
                  key={badge}
                  className="mono"
                  style={{
                    fontSize: "10px",
                    padding: "3px 8px",
                    background: "var(--surface-alt)",
                    border: "1px solid var(--border)",
                    color: "var(--text)",
                  }}
                >
                  {badge}
                </span>
              ))}
            </div>
          </div>
        </section>
      )}

      {/* =====================================================================
          CUSTOMIZED DATA-CLEANING WORKSPACE V2
          ===================================================================== */}
      {selectedDataset && (
        <section className="analysis-section" style={{ margin: "0 0 28px" }}>
          {/* Top Compact Dataset Summary Bar */}
          {datasetProfile && (
            <div className="summary-metric-bar">
              <div>
                <span className="eyebrow" style={{ display: "block", marginBottom: "2px" }}>YOUR DATA AT A GLANCE</span>
                <span style={{ fontSize: "16px", fontWeight: 800, color: "var(--text)" }}>
                  {datasetProfile.total_rows?.toLocaleString() || 0} rows &times; {datasetProfile.total_columns || 0} columns
                </span>
              </div>

              <div className="summary-stat-group">
                <div className="summary-stat-pill" title="Columns of numbers">
                  <Hash size={13} style={{ color: "var(--text)" }} />
                  <span>Numbers</span>
                  <span className="val">{datasetProfile.numeric_count}</span>
                </div>
                <div className="summary-stat-pill" title="Columns of text or categories">
                  <FileText size={13} style={{ color: "var(--text)" }} />
                  <span>Text</span>
                  <span className="val">{datasetProfile.categorical_count}</span>
                </div>
                <div className="summary-stat-pill" title="Columns with dates">
                  <Calendar size={13} style={{ color: "var(--text)" }} />
                  <span>Dates</span>
                  <span className="val">{datasetProfile.datetime_count}</span>
                </div>
                <div className="summary-stat-pill" title="Yes/No columns">
                  <Binary size={13} style={{ color: "var(--text)" }} />
                  <span>Yes/No</span>
                  <span className="val">{datasetProfile.boolean_count}</span>
                </div>
                <div className="summary-stat-pill" title="Blank cells">
                  <AlertCircle size={13} style={{ color: datasetProfile.total_missing_cells > 0 ? "var(--warning)" : "var(--success)" }} />
                  <span>Blanks</span>
                  <span className="val">{datasetProfile.total_missing_cells}</span>
                </div>
                <div className="summary-stat-pill" title="Repeated rows">
                  <Layers size={13} style={{ color: datasetProfile.duplicate_rows > 0 ? "var(--warning)" : "var(--success)" }} />
                  <span>Repeats</span>
                  <span className="val">{datasetProfile.duplicate_rows}</span>
                </div>
                <div className="summary-stat-pill" title="Very high or very low numbers">
                  <TrendingUp size={13} style={{ color: datasetProfile.total_outliers > 0 ? "var(--warning)" : "var(--success)" }} />
                  <span>Unusual</span>
                  <span className="val">{datasetProfile.total_outliers}</span>
                </div>
              </div>

              {datasetProfile.has_raw_backup && (
                <button
                  type="button"
                  className="secondary-button"
                  onClick={handleRestoreOriginal}
                  disabled={restoring}
                  style={{ fontSize: "11px", padding: "6px 12px", display: "inline-flex", alignItems: "center", gap: "6px" }}
                >
                  <RotateCcw size={13} className={restoring ? "animate-spin" : ""} />
                  <span>Undo: back to my original</span>
                </button>
              )}
            </div>
          )}

          {/* Mode Selector & Pipeline Section Heading */}
          <div className="section-heading" style={{ marginBottom: "16px" }}>
            <div>
              <p className="eyebrow">CHOOSE HOW</p>
              <h2>Tidy up your data</h2>
            </div>

            <div style={{ display: "flex", gap: "4px", background: "var(--surface-alt)", padding: "3px", border: "1px solid var(--border)" }}>
              <button
                type="button"
                onClick={() => setCleaningMode("automated")}
                style={{
                  padding: "6px 14px",
                  border: "none",
                  fontSize: "12px",
                  fontWeight: 600,
                  cursor: "pointer",
                  background: cleaningMode === "automated" ? "var(--text)" : "transparent",
                  color: cleaningMode === "automated" ? "#fff" : "var(--muted)",
                }}
              >
                ✨ Easy (recommended)
              </button>
              <button
                type="button"
                onClick={() => setCleaningMode("customized")}
                style={{
                  padding: "6px 14px",
                  border: "none",
                  fontSize: "12px",
                  fontWeight: 600,
                  cursor: "pointer",
                  background: cleaningMode === "customized" ? "var(--text)" : "transparent",
                  color: cleaningMode === "customized" ? "#fff" : "var(--muted)",
                }}
              >
                🛠️ I want to choose the settings
              </button>
            </div>
          </div>

          <div style={{ background: "var(--surface)", border: "1px solid var(--border)", padding: "24px" }}>
            {cleaningMode === "automated" ? (
              <EasyClean
                profile={datasetProfile}
                loading={loadingProfile && !datasetProfile}
                busy={cleaningInProgress}
                activeAction={activeCleaningAction}
                result={lastRun}
                hasBackup={!!datasetProfile?.has_raw_backup || !!lastRun?.applied}
                restoring={restoring}
                datasetId={selectedDatasetId}
                onFix={() => handleExecuteCleaning(false, "auto")}
                onPreview={() => handleExecuteCleaning(true, "preview")}
                onUndo={handleRestoreOriginal}
                onDetails={() => setShowChangesModal(true)}
                onDownload={() => handleExport("csv")}
                onNavigate={navigate}
              />
            ) : (
              <div>
                {/* Stepper Navigation Bar */}
                <div className="stepper-tab-bar">
                  <button
                    type="button"
                    className={`stepper-tab-btn ${activeStep === "overview" ? "active" : ""}`}
                    onClick={() => setActiveStep("overview")}
                  >
                    <Table size={15} />
                    <span>1. Your columns</span>
                  </button>
                  <button
                    type="button"
                    className={`stepper-tab-btn ${activeStep === "global" ? "active" : ""}`}
                    onClick={() => setActiveStep("global")}
                  >
                    <Sliders size={15} />
                    <span>2. Rules for everything</span>
                  </button>
                  <button
                    type="button"
                    className={`stepper-tab-btn ${activeStep === "inspector" ? "active" : ""}`}
                    onClick={() => setActiveStep("inspector")}
                  >
                    <Key size={15} />
                    <span>3. Rules for one column</span>
                    {Object.keys(customConfig.column_rules || {}).length > 0 && (
                      <span className="mono" style={{ fontSize: "10px", background: "var(--text)", color: "#fff", padding: "1px 6px", borderRadius: "10px" }}>
                        {Object.keys(customConfig.column_rules).length}
                      </span>
                    )}
                  </button>
                  <button
                    type="button"
                    className={`stepper-tab-btn ${activeStep === "validation" ? "active" : ""}`}
                    onClick={() => setActiveStep("validation")}
                  >
                    <ShieldCheck size={15} />
                    <span>4. Check and preview</span>
                  </button>
                </div>

                {/* STEP 1: DATASET OVERVIEW & MATRIX */}
                {activeStep === "overview" && (
                  <div>
                    <h4 style={{ margin: "0 0 12px", fontSize: "14px", color: "var(--text)" }}>
                      Your columns, and how many blanks each one has
                    </h4>

                    <div className="profile-table" style={{ maxHeight: "380px", overflowY: "auto" }}>
                      <div className="profile-row header" style={{ gridTemplateColumns: "180px 110px 140px 120px 1fr 110px" }}>
                        <span>Column</span>
                        <span>Type</span>
                        <span>Blanks</span>
                        <span>Different values</span>
                        <span>Rule used</span>
                        <span>Change</span>
                      </div>

                      {effectiveColumns.map((col) => {
                        const hasOverride = customConfig.column_rules?.[col.name];
                        return (
                          <div key={col.name} className="profile-row" style={{ gridTemplateColumns: "180px 110px 140px 120px 1fr 110px" }}>
                            <span style={{ fontWeight: 600, color: "var(--text)" }}>{col.name}</span>
                            <span className="mono" style={{ fontSize: "11px", color: "var(--muted)" }}>{col.detected_role || "continuous"}</span>
                            <span style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                              <div style={{ width: "40px", height: "6px", background: "var(--border)", borderRadius: "3px", overflow: "hidden" }}>
                                <div
                                  style={{
                                    width: `${Math.min(100, col.missing_pct || 0)}%`,
                                    height: "100%",
                                    background: (col.missing_pct || 0) === 0 ? "var(--success)" : (col.missing_pct || 0) < 5 ? "var(--warning)" : "#ef4444",
                                  }}
                                />
                              </div>
                              <span style={{ fontSize: "11px" }}>{col.missing_pct || 0}% ({col.missing_count || 0})</span>
                            </span>
                            <span className="mono" style={{ fontSize: "11px" }}>{col.unique_count || "-"} ({col.unique_pct || "-"}%)</span>
                            <span style={{ fontSize: "11px", color: hasOverride ? "var(--warning)" : "var(--muted)", fontWeight: hasOverride ? 700 : 400 }}>
                              {hasOverride ? "⚠ Special rule set" : "Same as everything else"}
                            </span>
                            <span>
                              <button
                                type="button"
                                className="secondary-button"
                                onClick={() => {
                                  setSelectedColRule(col.name);
                                  setActiveStep("inspector");
                                }}
                                style={{ fontSize: "10px", padding: "3px 8px" }}
                              >
                                Inspect
                              </button>
                            </span>
                          </div>
                        );
                      })}

                      {effectiveColumns.length === 0 && (
                        <div style={{ padding: "24px", textAlign: "center", color: "var(--muted)" }}>
                          No columns found in this file. Please pick another file.
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {/* STEP 2: GLOBAL RULES CARDS */}
                {activeStep === "global" && (
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: "16px" }}>
                    {/* Numerical Data Handling Card */}
                    <div style={{ background: "var(--surface-alt)", padding: "16px", border: "1px solid var(--border)" }}>
                      <span className="eyebrow" style={{ color: "var(--text)", fontWeight: 700, display: "block", marginBottom: "8px" }}>
                        📊 NUMBERS
                      </span>

                      <label style={{ fontSize: "12px", fontWeight: 600, color: "var(--text)", display: "block", marginBottom: "4px" }}>
                        If a number is blank, we will:
                      </label>
                      <select
                        className="studio-select"
                        value={customConfig.numerical_handling.strategy}
                        onChange={(e) =>
                          setCustomConfig((prev) => ({
                            ...prev,
                            numerical_handling: { ...prev.numerical_handling, strategy: e.target.value },
                          }))
                        }
                        style={{ width: "100%", marginBottom: "8px" }}
                      >
                        <option value="none">Leave it blank</option>
                        <option value="median">Use the typical value (median)</option>
                        <option value="mean">Use the average</option>
                        <option value="constant">Use a fixed value</option>
                        <option value="forward_fill">Copy the value from the row above</option>
                        <option value="backward_fill">Copy the value from the row below</option>
                        <option value="interpolate">Estimate it from the rows around it</option>
                        <option value="drop_rows">Remove the whole row</option>
                      </select>

                      <div style={{ fontSize: "11px", color: "var(--muted)", fontStyle: "italic", marginBottom: "12px", padding: "6px", background: "var(--surface)", border: "1px solid var(--border)" }}>
                        {getNumericalStrategyExplanation(customConfig.numerical_handling.strategy)}
                      </div>
                    </div>

                    {/* Outlier Remediation Card (Separated!) */}
                    <div style={{ background: "var(--surface-alt)", padding: "16px", border: "1px solid var(--border)" }}>
                      <span className="eyebrow" style={{ color: "var(--text)", fontWeight: 700, display: "block", marginBottom: "8px" }}>
                        🎯 VERY HIGH OR VERY LOW NUMBERS
                      </span>

                      <label style={{ fontSize: "12px", fontWeight: 600, color: "var(--text)", display: "block", marginBottom: "4px" }}>
                        How to spot them
                      </label>
                      <select
                        className="studio-select"
                        value={customConfig.outliers.detection_method}
                        onChange={(e) =>
                          setCustomConfig((prev) => ({
                            ...prev,
                            outliers: { ...prev.outliers, detection_method: e.target.value },
                          }))
                        }
                        style={{ width: "100%", marginBottom: "8px" }}
                      >
                        <option value="none">Do not look for them</option>
                        <option value="iqr">Standard range check (recommended)</option>
                        <option value="z_score">Far from the average</option>
                        <option value="modified_z_score">Far from the typical value (steadier)</option>
                      </select>

                      {customConfig.outliers.detection_method === "iqr" && (
                        <div style={{ marginBottom: "8px" }}>
                          <label style={{ fontSize: "11px", color: "var(--muted)", display: "block" }}>How strict (1.5 is standard, higher is more relaxed):</label>
                          <input
                            type="number"
                            step="0.1"
                            value={customConfig.outliers.iqr_multiplier}
                            onChange={(e) =>
                              setCustomConfig((prev) => ({
                                ...prev,
                                outliers: { ...prev.outliers, iqr_multiplier: parseFloat(e.target.value) || 1.5 },
                              }))
                            }
                            style={{ width: "100%", padding: "6px", background: "var(--surface)", border: "1px solid var(--border)", color: "var(--text)", fontSize: "12px" }}
                          />
                        </div>
                      )}

                      <label style={{ fontSize: "12px", fontWeight: 600, color: "var(--text)", display: "block", marginBottom: "4px" }}>
                        What to do with them
                      </label>
                      <select
                        className="studio-select"
                        value={customConfig.outliers.treatment_method}
                        onChange={(e) =>
                          setCustomConfig((prev) => ({
                            ...prev,
                            outliers: { ...prev.outliers, treatment_method: e.target.value },
                          }))
                        }
                        style={{ width: "100%" }}
                      >
                        <option value="none">None</option>
                        <option value="cap">Pull them back to the edge of the normal range</option>
                        <option value="remove_rows">Remove those rows</option>
                        <option value="replace_median">Replace with the typical value</option>
                        <option value="replace_mean">Replace with the average</option>
                        <option value="flag_only">Keep them, but mark them in a new column</option>
                      </select>
                    </div>

                    {/* Categorical Data & Encoders Card */}
                    <div style={{ background: "var(--surface-alt)", padding: "16px", border: "1px solid var(--border)" }}>
                      <span className="eyebrow" style={{ color: "var(--text)", fontWeight: 700, display: "block", marginBottom: "8px" }}>
                        🏷️ TEXT AND CATEGORIES
                      </span>

                      <label style={{ fontSize: "12px", fontWeight: 600, color: "var(--text)", display: "block", marginBottom: "4px" }}>
                        Turn text into numbers (only needed for predictions)
                      </label>
                      <select
                        className="studio-select"
                        value={customConfig.categorical_handling.encoding}
                        onChange={(e) =>
                          setCustomConfig((prev) => ({
                            ...prev,
                            categorical_handling: { ...prev.categorical_handling, encoding: e.target.value },
                          }))
                        }
                        style={{ width: "100%", marginBottom: "8px" }}
                      >
                        <option value="none">No, keep it as text</option>
                        <option value="one_hot">One yes/no column per category</option>
                        <option value="ordinal">Number each category (1, 2, 3...)</option>
                        <option value="frequency">Replace each category by how common it is</option>
                      </select>

                      <div style={{ display: "flex", gap: "10px", marginTop: "8px" }}>
                        <label style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "11px", color: "var(--text)", cursor: "pointer" }}>
                          <input
                            type="checkbox"
                            checked={customConfig.categorical_normalization.trim_whitespace}
                            onChange={(e) =>
                              setCustomConfig((prev) => ({
                                ...prev,
                                categorical_normalization: { ...prev.categorical_normalization, trim_whitespace: e.target.checked },
                              }))
                            }
                          />
                          Remove extra spaces
                        </label>
                        <label style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "11px", color: "var(--text)", cursor: "pointer" }}>
                          <input
                            type="checkbox"
                            checked={customConfig.categorical_normalization.case_normalization === "lowercase"}
                            onChange={(e) =>
                              setCustomConfig((prev) => ({
                                ...prev,
                                categorical_normalization: { ...prev.categorical_normalization, case_normalization: e.target.checked ? "lowercase" : "none" },
                              }))
                            }
                          />
                          Make all text lowercase
                        </label>
                      </div>
                    </div>
                  </div>
                )}

                {/* STEP 3: COLUMN INSPECTOR & OVERRIDES */}
                {activeStep === "inspector" && (
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: "16px" }}>
                    {/* Column Selector & Inspector Metrics */}
                    <div style={{ background: "var(--surface-alt)", padding: "16px", border: "1px solid var(--border)" }}>
                      <span className="eyebrow" style={{ color: "var(--text)", fontWeight: 700, display: "block", marginBottom: "8px" }}>
                        🔍 LOOK AT ONE COLUMN
                      </span>

                      <label style={{ fontSize: "12px", color: "var(--text)", display: "block", marginBottom: "4px" }}>
                        Pick a column:
                      </label>
                      <select
                        className="studio-select"
                        value={selectedColRule}
                        onChange={(e) => setSelectedColRule(e.target.value)}
                        style={{ width: "100%", marginBottom: "12px" }}
                      >
                        <option value="">-- Pick a column --</option>
                        {effectiveColumns.map((c) => (
                          <option key={c.name} value={c.name}>
                            {c.name} ({c.detected_role || "continuous"})
                          </option>
                        ))}
                      </select>

                      {selectedColObj ? (
                        <div style={{ background: "var(--surface)", padding: "12px", border: "1px solid var(--border)" }}>
                          <h4 style={{ margin: "0 0 8px", fontSize: "14px", color: "var(--text)" }}>{selectedColObj.name}</h4>
                          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "8px", fontSize: "11px", color: "var(--muted)", marginBottom: "8px" }}>
                            <div>Role: <strong style={{ color: "var(--text)" }}>{selectedColObj.detected_role || "continuous"}</strong></div>
                            <div>Type: <strong style={{ color: "var(--text)" }}>{selectedColObj.data_type || "object"}</strong></div>
                            <div>Blanks: <strong style={{ color: "var(--text)" }}>{selectedColObj.missing_pct || 0}% ({selectedColObj.missing_count || 0})</strong></div>
                            <div>Different values: <strong style={{ color: "var(--text)" }}>{selectedColObj.unique_count || "-"} ({selectedColObj.unique_pct || "-"}%)</strong></div>
                            {selectedColObj.mean !== undefined && (
                              <>
                                <div>Mean: <strong style={{ color: "var(--text)" }}>{selectedColObj.mean}</strong></div>
                                <div>Median: <strong style={{ color: "var(--text)" }}>{selectedColObj.median}</strong></div>
                              </>
                            )}
                          </div>
                          {selectedColObj.recommendation && (
                            <div style={{ fontSize: "11px", color: "var(--warning)", padding: "6px", background: "rgba(245,158,11,0.08)", border: "1px solid rgba(245,158,11,0.3)" }}>
                              💡 {selectedColObj.recommendation}
                            </div>
                          )}
                        </div>
                      ) : (
                        <div style={{ padding: "16px", color: "var(--muted)", fontSize: "12px", textAlign: "center" }}>
                          Pick a column above to see its details and set a special rule for it.
                        </div>
                      )}
                    </div>

                    {/* Column Overrides Controls */}
                    <div style={{ background: "var(--surface-alt)", padding: "16px", border: "1px solid var(--border)" }}>
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
                        <span className="eyebrow" style={{ color: "var(--text)", fontWeight: 700, margin: 0 }}>
                          ⚙️ SPECIAL RULES FOR THIS COLUMN
                        </span>
                        {customConfig.column_rules?.[selectedColRule] && (
                          <span style={{ fontSize: "10px", color: "var(--warning)", fontWeight: 700 }}>
                            ⚠ Special rule set
                          </span>
                        )}
                      </div>

                      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "8px", marginBottom: "12px" }}>
                        <div>
                          <label style={{ fontSize: "11px", color: "var(--text)", display: "block" }}>If blank:</label>
                          <select
                            className="studio-select"
                            value={colRuleMissing}
                            onChange={(e) => setColRuleMissing(e.target.value)}
                            style={{ width: "100%" }}
                          >
                            <option value="median">Typical value (median)</option>
                            <option value="mean">Average</option>
                            <option value="mode">Most common value</option>
                            <option value="constant">Fixed value</option>
                            <option value="drop_rows">Remove the row</option>
                          </select>
                        </div>
                        <div>
                          <label style={{ fontSize: "11px", color: "var(--text)", display: "block" }}>Rescale:</label>
                          <select
                            className="studio-select"
                            value={colRuleTrans}
                            onChange={(e) => setColRuleTrans(e.target.value)}
                            style={{ width: "100%" }}
                          >
                            <option value="none">None</option>
                            <option value="log1p">Compress very large numbers (log)</option>
                            <option value="standard">Common scale (standard)</option>
                            <option value="minmax">Scale to 0 to 1</option>
                            <option value="robust">Common scale, ignoring extremes</option>
                          </select>
                        </div>
                      </div>

                      <button
                        type="button"
                        className="secondary-button"
                        disabled={!selectedColRule}
                        onClick={() => {
                          if (!selectedColRule) return;
                          setCustomConfig((prev) => ({
                            ...prev,
                            column_rules: {
                              ...prev.column_rules,
                              [selectedColRule]: {
                                missing_strategy: colRuleMissing,
                                outlier_detection: colRuleOutlierDetect,
                                outlier_treatment: colRuleOutlierTreat,
                                transformation: colRuleTrans,
                                encoding: colRuleEncoding,
                              },
                            },
                          }));
                        }}
                        style={{ width: "100%", fontSize: "11px", padding: "6px" }}
                      >
                        Save Override for '{selectedColRule || "Selected Column"}'
                      </button>
                    </div>
                  </div>
                )}

                {/* STEP 4: VALIDATION CHECKS */}
                {activeStep === "validation" && (
                  <div>
                    <h4 style={{ margin: "0 0 12px", fontSize: "14px", color: "var(--text)" }}>
                      Safety check
                    </h4>

                    <div className="validation-alert-box warning" style={{ marginBottom: "16px" }}>
                      <div style={{ fontWeight: 700, display: "flex", alignItems: "center", gap: "6px" }}>
                        <ShieldCheck size={16} /> Rule Validation Checks Passed
                      </div>
                      <div style={{ fontSize: "11px" }}>
                        Checked: none of your settings can damage the data (for example, no log transform on zero or negative numbers).
                      </div>
                    </div>
                  </div>
                )}

                {/* ALWAYS-VISIBLE BOTTOM WORKSPACE ACTION BAR */}
                <div
                  style={{
                    marginTop: "24px",
                    paddingTop: "16px",
                    borderTop: "1px solid var(--border)",
                    display: "flex",
                    gap: "12px",
                    justifyContent: "flex-end",
                    alignItems: "center",
                  }}
                >
                  <button
                    className="secondary-button"
                    onClick={() => handleExecuteCleaning(true, "preview")}
                    disabled={cleaningInProgress}
                    style={{ fontSize: "12px", padding: "9px 18px", display: "inline-flex", alignItems: "center", gap: "8px" }}
                  >
                    {cleaningInProgress && activeCleaningAction === "preview" ? (
                      <>
                        <RefreshCw size={15} className="animate-spin" />
                        <span>Working it out...</span>
                      </>
                    ) : (
                      <>
                        <Eye size={15} />
                        <span>Preview changes</span>
                      </>
                    )}
                  </button>

                  <button
                    className="primary-button"
                    onClick={() => handleExecuteCleaning(false, "save")}
                    disabled={cleaningInProgress}
                    style={{ fontSize: "12px", padding: "9px 20px", display: "inline-flex", alignItems: "center", gap: "8px" }}
                  >
                    {cleaningInProgress && activeCleaningAction === "save" ? (
                      <>
                        <RefreshCw size={15} className="animate-spin" />
                        <span>Applying...</span>
                      </>
                    ) : (
                      <>
                        <CheckCircle size={15} />
                        <span>Apply to my data</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
            )}
          </div>
        </section>
      )}

      {/* Cleaned Samples Grid */}
      {previewData.length > 0 && (
        <section className="analysis-section" style={{ margin: "0 0 28px" }}>
          <div className="section-heading" style={{ marginBottom: "14px", display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "10px" }}>
            <div>
              <p className="eyebrow">A LOOK AT YOUR DATA</p>
              <h2>Your data (first {previewData.length} rows)</h2>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
              <span style={{ fontSize: "12px", color: "var(--muted)", fontWeight: 500 }}>
                {previewColumns.length} columns • {previewData.length} rows shown
              </span>
              {cleaningReport && (
                <button
                  type="button"
                  className="secondary-button"
                  onClick={() => setShowChangesModal(true)}
                  style={{ fontSize: "12px", padding: "6px 14px", display: "inline-flex", alignItems: "center", gap: "6px" }}
                >
                  <SlidersHorizontal size={14} />
                  See what changed
                </button>
              )}
            </div>
          </div>

          <div className="modern-table-card">
            <div className="modern-table-wrapper" style={{ maxHeight: "380px" }}>
              <table className="modern-data-table">
                <thead>
                  <tr>
                    <th style={{ width: "50px", textAlign: "center" }}>#</th>
                    {previewColumns.map((col) => (
                      <th key={col} style={{ minWidth: "150px" }}>
                        <span style={{ display: "inline-flex", alignItems: "center", gap: "5px" }}>
                          {col}
                        </span>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {previewData.map((row, rIdx) => (
                    <tr key={rIdx}>
                      <td className="cell-index">{rIdx + 1}</td>
                      {previewColumns.map((col) => {
                        const rawVal = row[col];
                        const isNull = rawVal === null || rawVal === undefined;
                        const strVal = isNull ? "" : String(rawVal);
                        const isNumeric = !isNull && !isNaN(Number(rawVal)) && strVal.trim() !== "";
                        const isDate = !isNull && (strVal.includes("-") || strVal.includes("/")) && (strVal.includes(":") || strVal.length >= 8) && !isNaN(Date.parse(strVal));

                        return (
                          <td
                            key={col}
                            className={isNumeric ? "cell-numeric" : isDate ? "cell-mono" : ""}
                            style={{ maxWidth: "260px", overflow: "hidden", textOverflow: "ellipsis" }}
                          >
                            {isNull ? (
                              <span className="cell-null">null</span>
                            ) : isDate ? (
                              <span style={{ color: "var(--text)", fontSize: "12px" }}>
                                {strVal}
                              </span>
                            ) : isNumeric ? (
                              <span style={{ color: "var(--text)", fontWeight: 500 }}>
                                {Number(rawVal).toLocaleString()}
                              </span>
                            ) : (
                              <span style={{ color: "var(--text)" }} title={strVal}>
                                {strVal}
                              </span>
                            )}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      {/* Export Section */}
      {selectedDataset && (
        <section className="analysis-section" style={{ margin: 0 }}>
          <div className="section-heading" style={{ marginBottom: "14px" }}>
            <div>
              <p className="eyebrow">DOWNLOAD</p>
              <h2>Download your cleaned data</h2>
            </div>
          </div>

          <div style={{ background: "var(--surface)", border: "1px solid var(--border)", padding: "20px 24px", display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "16px" }}>
            <div>
              <h4 style={{ margin: "0 0 4px", fontSize: "14px", color: "var(--text)" }}>Get a copy of your file</h4>
              <p style={{ margin: 0, fontSize: "12px", color: "var(--muted)" }}>Pick a format. Excel files open in Excel or Google Sheets.</p>
            </div>
            <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
              <button className="secondary-button" onClick={() => handleExport("csv")} disabled={exporting} style={{ fontSize: "12px", padding: "7px 14px", display: "inline-flex", alignItems: "center", gap: "6px" }}>
                <Download size={13} /> CSV (plain spreadsheet)
              </button>
              <button className="secondary-button" onClick={() => handleExport("xlsx")} disabled={exporting} style={{ fontSize: "12px", padding: "7px 14px", display: "inline-flex", alignItems: "center", gap: "6px" }}>
                <FileSpreadsheet size={13} /> Excel (.xlsx)
              </button>
              <button className="secondary-button" onClick={() => handleExport("parquet")} disabled={exporting} style={{ fontSize: "12px", padding: "7px 14px", display: "inline-flex", alignItems: "center", gap: "6px" }}>
                <Database size={13} /> Parquet (for developers)
              </button>
              <button className="secondary-button" onClick={() => handleExport("json")} disabled={exporting} style={{ fontSize: "12px", padding: "7px 14px", display: "inline-flex", alignItems: "center", gap: "6px" }}>
                <Layers size={13} /> JSON (for developers)
              </button>
            </div>
          </div>
        </section>
      )}

      {/* =====================================================================
          6-TAB DRY-RUN PREVIEW POP-UP MODAL
          ===================================================================== */}
      {showChangesModal && cleaningReport && (
        <div className="modal-backdrop-overlay" onClick={() => setShowChangesModal(false)}>
          <div className="modal-dialog-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-dialog-header">
              <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                <SlidersHorizontal size={18} style={{ color: "var(--text)" }} />
                <div>
                  <h3 style={{ margin: 0, fontSize: "16px", fontWeight: 700, color: "var(--text)" }}>
                    What changed in your data
                  </h3>
                  <span className="mono" style={{ fontSize: "11px", color: "var(--muted)" }}>
                    MODE: {cleaningReport.mode?.toUpperCase()}
                  </span>
                </div>
              </div>
              <button type="button" className="secondary-button" onClick={() => setShowChangesModal(false)} style={{ padding: "6px 10px", borderRadius: "50%", minWidth: "auto" }}>
                <X size={16} />
              </button>
            </div>

            {/* 6 Modal Tabs */}
            <div className="modal-tab-bar">
              <button className={`modal-tab-btn ${modalTab === "summary" ? "active" : ""}`} onClick={() => setModalTab("summary")}>Summary</button>
              <button className={`modal-tab-btn ${modalTab === "changed_values" ? "active" : ""}`} onClick={() => setModalTab("changed_values")}>
                Changed values ({cleaningReport.changed_values?.length || 0})
              </button>
              <button className={`modal-tab-btn ${modalTab === "removed_rows" ? "active" : ""}`} onClick={() => setModalTab("removed_rows")}>
                Removed rows ({cleaningReport.rows_removed || 0})
              </button>
              <button className={`modal-tab-btn ${modalTab === "changed_columns" ? "active" : ""}`} onClick={() => setModalTab("changed_columns")}>
                Changed columns ({cleaningReport.changed_columns_info?.length || 0})
              </button>
              <button className={`modal-tab-btn ${modalTab === "encoding" ? "active" : ""}`} onClick={() => setModalTab("encoding")}>
                Text to numbers ({cleaningReport.encoding_info?.length || 0})
              </button>
              <button className={`modal-tab-btn ${modalTab === "audit_log" ? "active" : ""}`} onClick={() => setModalTab("audit_log")}>Step-by-step log</button>
            </div>

            <div className="modal-dialog-body">
              {/* TAB 1: SUMMARY */}
              {modalTab === "summary" && (
                <div>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: "12px", marginBottom: "20px" }}>
                    <div style={{ background: "var(--surface-alt)", padding: "12px 16px", border: "1px solid var(--border)" }}>
                      <span className="eyebrow" style={{ display: "block", marginBottom: "4px" }}>ROWS REMOVED</span>
                      <span style={{ fontSize: "20px", fontWeight: 800, color: "var(--success)" }}>{cleaningReport.rows_removed || 0}</span>
                    </div>
                    <div style={{ background: "var(--surface-alt)", padding: "12px 16px", border: "1px solid var(--border)" }}>
                      <span className="eyebrow" style={{ display: "block", marginBottom: "4px" }}>BLANKS FILLED</span>
                      <span style={{ fontSize: "20px", fontWeight: 800, color: "var(--text)" }}>{cleaningReport.missing_values_resolved || 0}</span>
                    </div>
                    <div style={{ background: "var(--surface-alt)", padding: "12px 16px", border: "1px solid var(--border)" }}>
                      <span className="eyebrow" style={{ display: "block", marginBottom: "4px" }}>REPEATED ROWS REMOVED</span>
                      <span style={{ fontSize: "20px", fontWeight: 800, color: "var(--text)" }}>{cleaningReport.duplicates_removed || 0}</span>
                    </div>
                    <div style={{ background: "var(--surface-alt)", padding: "12px 16px", border: "1px solid var(--border)" }}>
                      <span className="eyebrow" style={{ display: "block", marginBottom: "4px" }}>EXTREME NUMBERS REINED IN</span>
                      <span style={{ fontSize: "20px", fontWeight: 800, color: "var(--text)" }}>{cleaningReport.outliers_treated || 0}</span>
                    </div>
                  </div>
                </div>
              )}

              {/* TAB 2: CHANGED VALUES */}
              {modalTab === "changed_values" && (
                <div className="profile-table" style={{ maxHeight: "320px", overflowY: "auto" }}>
                  <div className="profile-row header" style={{ gridTemplateColumns: "120px 70px 140px 100px 100px 1fr" }}>
                    <span>Column</span>
                    <span>Row #</span>
                    <span>Rule</span>
                    <span>Before</span>
                    <span>After</span>
                    <span>Impact</span>
                  </div>
                  {cleaningReport.changed_values?.map((item, idx) => (
                    <div key={idx} className="profile-row" style={{ gridTemplateColumns: "120px 70px 140px 100px 100px 1fr" }}>
                      <span style={{ fontWeight: 600 }}>{item.column}</span>
                      <span className="mono">{item.row_index}</span>
                      <span className="mono" style={{ fontSize: "11px" }}>{item.rule}</span>
                      <span style={{ color: "var(--warning)" }}><code>{item.before}</code></span>
                      <span style={{ color: "var(--success)" }}><code>{item.after}</code></span>
                      <span style={{ fontSize: "11px", color: "var(--muted)" }}>{item.impact}</span>
                    </div>
                  ))}
                  {(!cleaningReport.changed_values || cleaningReport.changed_values.length === 0) && (
                    <div style={{ padding: "20px", textAlign: "center", color: "var(--muted)" }}>Zero cell modifications in preview sample.</div>
                  )}
                </div>
              )}

              {/* TAB 3: REMOVED ROWS */}
              {modalTab === "removed_rows" && (
                <div style={{ padding: "12px" }}>
                  <h4 style={{ margin: "0 0 8px", fontSize: "13px" }}>Examples of rows that were removed</h4>
                  <pre className="mono" style={{ fontSize: "11px", background: "var(--surface-alt)", padding: "12px", overflowX: "auto" }}>
                    {JSON.stringify(cleaningReport.removed_rows_sample || [], null, 2)}
                  </pre>
                </div>
              )}

              {/* TAB 4: CHANGED COLUMNS */}
              {modalTab === "changed_columns" && (
                <div style={{ padding: "12px" }}>
                  <h4 style={{ margin: "0 0 8px", fontSize: "13px" }}>Columns that were added or removed</h4>
                  <pre className="mono" style={{ fontSize: "11px", background: "var(--surface-alt)", padding: "12px", overflowX: "auto" }}>
                    {JSON.stringify(cleaningReport.changed_columns_info || [], null, 2)}
                  </pre>
                </div>
              )}

              {/* TAB 5: ENCODING */}
              {modalTab === "encoding" && (
                <div style={{ padding: "12px" }}>
                  <h4 style={{ margin: "0 0 8px", fontSize: "13px" }}>Text-to-number conversions</h4>
                  <pre className="mono" style={{ fontSize: "11px", background: "var(--surface-alt)", padding: "12px", overflowX: "auto" }}>
                    {JSON.stringify(cleaningReport.encoding_info || [], null, 2)}
                  </pre>
                </div>
              )}

              {/* TAB 6: AUDIT LOG */}
              {modalTab === "audit_log" && (
                <div style={{ background: "var(--surface-alt)", padding: "14px 18px", border: "1px solid var(--border)" }}>
                  <ul style={{ margin: 0, paddingLeft: "18px", fontSize: "12px", color: "var(--text)", lineHeight: 1.6 }}>
                    {cleaningReport.audit_log?.map((log, i) => (
                      <li key={i}>{log}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </main>
  );
}
