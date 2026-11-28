import React from "react";
import { AlertTriangle, RefreshCw, Home } from "lucide-react";

export class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null, errorInfo: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, errorInfo) {
    console.error("ErrorBoundary caught an error:", error, errorInfo);
    this.setState({ errorInfo });
  }

  handleReset = () => {
    try {
      // Clear potentially corrupted workspace caches
      Object.keys(localStorage).forEach((key) => {
        if (key.startsWith("ml_benchmark_") || key.startsWith("cached_datasets")) {
          localStorage.removeItem(key);
        }
      });
    } catch {
      // ignore
    }
    this.setState({ hasError: false, error: null, errorInfo: null });
    window.location.reload();
  };

  render() {
    if (this.state.hasError) {
      return (
        <div
          style={{
            padding: "40px 24px",
            maxWidth: "700px",
            margin: "60px auto",
            background: "var(--surface, #ffffff)",
            border: "1px solid var(--border, #e2e8f0)",
            borderRadius: "12px",
            boxShadow: "0 10px 25px rgba(0,0,0,0.05)",
            textAlign: "center",
          }}
        >
          <div
            style={{
              width: "56px",
              height: "56px",
              borderRadius: "50%",
              background: "rgba(239, 68, 68, 0.1)",
              color: "#ef4444",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              margin: "0 auto 20px",
            }}
          >
            <AlertTriangle size={28} />
          </div>

          <h2 style={{ fontSize: "20px", color: "var(--text, #1e293b)", marginBottom: "8px" }}>
            Something went wrong loading this view
          </h2>

          <p style={{ fontSize: "14px", color: "var(--muted, #64748b)", marginBottom: "20px", lineHeight: "1.5" }}>
            {this.state.error?.message || "An unexpected error occurred while rendering the page component."}
          </p>

          {this.state.error?.stack && (
            <pre
              style={{
                textAlign: "left",
                padding: "12px 16px",
                background: "var(--surface-alt, #f8fafc)",
                border: "1px solid var(--border, #e2e8f0)",
                borderRadius: "6px",
                fontSize: "11px",
                color: "#dc2626",
                overflowX: "auto",
                maxHeight: "160px",
                marginBottom: "24px",
              }}
            >
              {this.state.error.stack}
            </pre>
          )}

          <div style={{ display: "flex", gap: "12px", justifyContent: "center", flexWrap: "wrap" }}>
            <button
              type="button"
              className="primary-button"
              onClick={this.handleReset}
              style={{ display: "inline-flex", alignItems: "center", gap: "8px", padding: "10px 20px" }}
            >
              <RefreshCw size={15} />
              <span>Clear Cache &amp; Reload</span>
            </button>
            <a
              href="/dashboard"
              className="secondary-button"
              style={{ display: "inline-flex", alignItems: "center", gap: "8px", padding: "10px 20px", textDecoration: "none" }}
            >
              <Home size={15} />
              <span>Return to Dashboard</span>
            </a>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}

export default ErrorBoundary;
