import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowUpRight, Sparkles } from "lucide-react";
import { getSamples, loadSample } from "../services/api";

/**
 * Built-in sample datasets (sales, churn, HR) so a new or guest user has something to
 * explore immediately. Loading is idempotent: an already-loaded sample just opens.
 */
export default function SamplePicker({ onLoaded, compact = false }) {
  const navigate = useNavigate();
  const [samples, setSamples] = useState([]);
  const [busyKey, setBusyKey] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    getSamples()
      .then((list) => {
        if (!cancelled) setSamples(list);
      })
      .catch(() => {
        // Samples are a convenience; stay quiet if the list can't load.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const open = async (sample) => {
    setError("");
    setBusyKey(sample.key);
    try {
      const { dataset_id: datasetId } = await loadSample(sample.key);
      if (onLoaded) onLoaded(datasetId, sample);
      navigate(`/analysis/${datasetId}`);
    } catch (err) {
      setError(err.response?.data?.detail || "Could not load the sample. Please try again.");
      setBusyKey("");
    }
  };

  if (samples.length === 0) return null;

  return (
    <section className={`sample-picker${compact ? " compact" : ""}`} aria-label="Sample datasets">
      <div className="section-heading">
        <div>
          <p className="eyebrow">NO FILE HANDY?</p>
          <h2>Try a sample dataset</h2>
        </div>
      </div>

      <div className="sample-grid">
        {samples.map((sample) => (
          <article className="sample-card" key={sample.key}>
            <div className="sample-card-top">
              <Sparkles size={16} aria-hidden="true" />
              <span className="mono">
                {sample.rows.toLocaleString()} rows · {sample.columns} columns
              </span>
            </div>
            <h3>{sample.title}</h3>
            <p>{sample.tagline}</p>
            <p className="sample-question">Ask: “{sample.questions[0]}”</p>
            <button
              type="button"
              className="open-button"
              onClick={() => open(sample)}
              disabled={!!busyKey}
            >
              {busyKey === sample.key ? "Opening…" : sample.dataset_id ? "Open" : "Explore"}
              <ArrowUpRight size={15} />
            </button>
          </article>
        ))}
      </div>

      {error && (
        <p role="alert" className="sample-error">
          {error}
        </p>
      )}
    </section>
  );
}
