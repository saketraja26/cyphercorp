import { useId, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight } from "lucide-react";
import demo from "../data/landingDemo.json";

/**
 * "Who it is for": Founder, Analyst, Student. Each tab shows a real question, the exact SQL
 * and the real result from running it on a built-in sample (see
 * backend/scripts/generate_landing_demo.py), plus a button that opens that sample in the
 * SQL analyst with the question already filled in.
 */

const pretty = (s) => s.replace(/_/g, " ");

function formatCell(col, value) {
  if (typeof value !== "number") return value;
  if (col.endsWith("_pct")) return `${value}%`;
  if (col.includes("revenue")) return `$${value.toLocaleString()}`;
  return value.toLocaleString();
}

export default function AudienceTabs({ isLoggedIn, onTry, busy, error }) {
  const [active, setActive] = useState(0);
  const baseId = useId();
  const tabRefs = useRef([]);
  const audiences = demo.audiences;
  const current = audiences[active];

  const onKeyDown = (e) => {
    const last = audiences.length - 1;
    let next = null;
    if (e.key === "ArrowRight") next = active === last ? 0 : active + 1;
    else if (e.key === "ArrowLeft") next = active === 0 ? last : active - 1;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = last;
    if (next !== null) {
      e.preventDefault();
      setActive(next);
      tabRefs.current[next]?.focus();
    }
  };

  return (
    <section id="who-its-for" className="audience-section" aria-labelledby="audience-heading">
      <div className="landing-section-container">
        <div className="landing-section-header">
          <span className="landing-tag">WHO IT IS FOR</span>
          <h2 id="audience-heading" className="landing-section-title">
            Built for people who have data and a question
          </h2>
          <p className="landing-section-sub">
            Pick the one that sounds like you. Each answer below is a real result from a built-in sample.
          </p>
        </div>

        <div className="audience-tabs" role="tablist" aria-label="Who it is for" onKeyDown={onKeyDown}>
          {audiences.map((a, i) => (
            <button
              key={a.key}
              ref={(el) => {
                tabRefs.current[i] = el;
              }}
              role="tab"
              type="button"
              id={`${baseId}-tab-${a.key}`}
              aria-selected={i === active}
              aria-controls={`${baseId}-panel`}
              tabIndex={i === active ? 0 : -1}
              className={`audience-tab${i === active ? " active" : ""}`}
              onClick={() => setActive(i)}
            >
              {a.label}
            </button>
          ))}
        </div>

        <div
          key={current.key}
          className="audience-panel"
          role="tabpanel"
          id={`${baseId}-panel`}
          aria-labelledby={`${baseId}-tab-${current.key}`}
        >
          <div className="audience-copy">
            <p className="audience-who">{current.who}</p>
            <p className="audience-lead">
              Ask the question in your own words. CypherCorp shows the exact SQL it ran, so you can check the answer.
            </p>
            {isLoggedIn ? (
              <Link to="/sql" className="landing-inline-cta">
                <span>Open the SQL analyst</span>
                <ArrowRight size={14} />
              </Link>
            ) : (
              <button
                type="button"
                className="landing-inline-cta stage-cta"
                onClick={() => onTry(current)}
                disabled={busy}
              >
                <span>{busy ? "Opening your workspace…" : "Try this question on the sample"}</span>
                <ArrowRight size={14} />
              </button>
            )}
            {error && (
              <p role="alert" className="landing-guest-error audience-error">
                {error}
              </p>
            )}
          </div>

          <div className="audience-card">
            <p className="audience-question">{current.question}</p>
            <pre className="stage-sql audience-sql" aria-label="SQL that was run">
              {current.sql}
            </pre>
            <div className="audience-table-wrap">
              <table className="audience-table">
                <thead>
                  <tr>
                    {current.columns.map((c) => (
                      <th key={c} className={typeof current.rows[0][c] === "number" ? "num" : ""}>
                        {pretty(c)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {current.rows.map((row, i) => (
                    <tr key={i} className={i === 0 ? "top" : ""}>
                      {current.columns.map((c) => (
                        <td key={c} className={typeof row[c] === "number" ? "mono num" : ""}>
                          {formatCell(c, row[c])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="audience-answer">{current.answer}</p>
            <p className="stage-source">Real result on the built-in {pretty(current.dataset.replace("sample_", ""))} sample.</p>
          </div>
        </div>
      </div>
    </section>
  );
}
