import { AlertCircle, ArrowRight, CheckCircle, Copy, Download, RefreshCw, RotateCcw, ShieldCheck, Sparkles, TrendingUp } from "lucide-react";

/**
 * The easy path through Data Studio, written for people who are not data specialists:
 * what we found, in plain words -> one button to fix it -> exactly what changed.
 * The detailed controls stay available under "I want to choose the settings".
 */

const AUTO_OUTLIER_MIN_DISTINCT = 10; // the automatic cleaner only reins in extreme values in columns this varied

function listNames(items, fmt, max = 3) {
  const shown = items.slice(0, max).map(fmt);
  const rest = items.length - shown.length;
  return rest > 0 ? `${shown.join(", ")} and ${rest} more` : shown.join(", ");
}

function findProblems(profile) {
  const cols = profile?.columns || [];
  const blanks = cols
    .filter((c) => (c.missing_count || 0) > 0)
    .sort((a, b) => (b.missing_count || 0) - (a.missing_count || 0));
  const unusual = cols
    .filter((c) => (c.outliers_count || 0) > 0 && Number(c.unique_count) >= AUTO_OUTLIER_MIN_DISTINCT)
    .sort((a, b) => (b.outliers_count || 0) - (a.outliers_count || 0));
  const repeats = profile?.duplicate_rows || 0;
  return { blanks, unusual, repeats, count: (blanks.length ? 1 : 0) + (unusual.length ? 1 : 0) + (repeats ? 1 : 0) };
}

export default function EasyClean({
  profile,
  loading,
  busy,
  activeAction,
  result,
  hasBackup,
  restoring,
  datasetId,
  onFix,
  onPreview,
  onUndo,
  onDetails,
  onDownload,
  onNavigate,
}) {
  const problems = findProblems(profile);
  const fixing = busy && activeAction === "auto";
  const previewing = busy && activeAction === "preview";

  const nextSteps = (
    <div className="easy-next">
      <p className="easy-next-label">What would you like to do next?</p>
      <div className="easy-next-buttons">
        <button type="button" className="secondary-button" onClick={() => onNavigate(`/sql/${datasetId}`)}>
          Ask a question about this data <ArrowRight size={14} />
        </button>
        <button type="button" className="secondary-button" onClick={() => onNavigate(`/forecast/${datasetId}`)}>
          <TrendingUp size={14} /> See what is coming next
        </button>
        <button type="button" className="secondary-button" onClick={onDownload}>
          <Download size={14} /> Download a copy
        </button>
      </div>
    </div>
  );

  // After a real cleanup: say exactly what happened.
  if (result?.applied) {
    const r = result.report || {};
    const lines = [
      [r.missing_values_resolved, (n) => `Filled ${n.toLocaleString()} blank value${n === 1 ? "" : "s"}`],
      [r.duplicates_removed, (n) => `Removed ${n.toLocaleString()} repeated row${n === 1 ? "" : "s"}`],
      [r.outliers_treated, (n) => `Reined in ${n.toLocaleString()} extreme number${n === 1 ? "" : "s"}`],
    ].filter(([n]) => n > 0);
    return (
      <div className="easy-clean">
        <div className="easy-result">
          <CheckCircle size={22} aria-hidden="true" />
          <div>
            <h3>All done. Your data is cleaner.</h3>
            {lines.length ? (
              <ul>
                {lines.map(([n, fmt]) => (
                  <li key={fmt(n)}>{fmt(n)}</li>
                ))}
              </ul>
            ) : (
              <p>We checked everything and nothing needed changing.</p>
            )}
            <div className="easy-result-actions">
              <button type="button" className="text-button" onClick={onDetails}>
                See every change
              </button>
              {hasBackup && (
                <button type="button" className="text-button" onClick={onUndo} disabled={restoring}>
                  <RotateCcw size={13} className={restoring ? "animate-spin" : ""} /> Undo and go back to my original
                </button>
              )}
            </div>
          </div>
        </div>
        {nextSteps}
      </div>
    );
  }

  return (
    <div className="easy-clean">
      <div className="easy-head">
        <h3>
          {loading
            ? "Checking your data..."
            : problems.count === 0
              ? "Your data looks clean. Nothing to fix."
              : `We found ${problems.count} thing${problems.count === 1 ? "" : "s"} to tidy up`}
        </h3>
        <p>
          <ShieldCheck size={14} aria-hidden="true" /> Your original file is kept safe, so you can undo any cleanup.
        </p>
      </div>

      {!loading && problems.count > 0 && (
        <ul className="easy-findings">
          {problems.blanks.length > 0 && (
            <li>
              <AlertCircle size={18} aria-hidden="true" />
              <div>
                <strong>
                  Blank spots in {problems.blanks.length} column{problems.blanks.length === 1 ? "" : "s"}
                </strong>
                <span>
                  {listNames(problems.blanks, (c) => `${c.name} (${c.missing_pct}% blank)`)}.
                </span>
                <em>We will fill numbers with a typical value and text with the most common one.</em>
              </div>
            </li>
          )}
          {problems.repeats > 0 && (
            <li>
              <Copy size={18} aria-hidden="true" />
              <div>
                <strong>
                  {problems.repeats.toLocaleString()} repeated row{problems.repeats === 1 ? "" : "s"}
                </strong>
                <span>Exact copies of another row, which would be counted twice.</span>
                <em>We will keep one copy of each.</em>
              </div>
            </li>
          )}
          {problems.unusual.length > 0 && (
            <li>
              <TrendingUp size={18} aria-hidden="true" />
              <div>
                <strong>Some very high or very low numbers</strong>
                <span>
                  In {listNames(problems.unusual, (c) => c.name)}. A few extreme entries can distort your totals and averages.
                </span>
                <em>We will pull extreme values back toward the normal range.</em>
              </div>
            </li>
          )}
        </ul>
      )}

      {!loading && problems.count > 0 && (
        <div className="easy-actions">
          <button type="button" className="primary-button" onClick={onFix} disabled={busy}>
            {fixing ? (
              <>
                <RefreshCw size={16} className="animate-spin" /> Cleaning up...
              </>
            ) : (
              <>
                <Sparkles size={16} /> Fix these for me
              </>
            )}
          </button>
          <button type="button" className="secondary-button" onClick={onPreview} disabled={busy}>
            {previewing ? "Working it out..." : "Show me what will change first"}
          </button>
        </div>
      )}

      {!loading && problems.count === 0 && nextSteps}
    </div>
  );
}
