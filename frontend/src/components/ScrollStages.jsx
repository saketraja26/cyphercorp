import { useRef } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, AlertTriangle, ShieldCheck, Trophy } from "lucide-react";
import demo from "../data/landingDemo.json";
import { easeOut, seg, useReducedMotion, useScrollProgress } from "../hooks/useScrollProgress";

/**
 * Three scroll-driven stages (understand, ask, predict). Every figure on screen comes from
 * running the real pipeline on the built-in customer-churn sample
 * (see backend/scripts/generate_landing_demo.py), so the animations show what the product
 * actually does. Reduced motion shows each stage's final state with no scroll effects.
 */

const INK = "#171717";
const LIME = "#d8ff3e";
const RED = "#d64545";

function formatSql(sql) {
  return sql
    .replace(/\s+FROM\s+/i, "\nFROM ")
    .replace(/\s+GROUP BY\s+/i, "\nGROUP BY ")
    .replace(/\s+ORDER BY\s+/i, "\nORDER BY ")
    .replace(/^SELECT\s+([^,]+),\s+/i, "SELECT $1,\n  ");
}

/* ───────────── Stage 1: understand ───────────── */

function HealthDial({ value, p }) {
  const t = easeOut(seg(p, 0.02, 0.42));
  const shown = Math.round(value * t);
  const r = 52;
  const c = 2 * Math.PI * r;
  return (
    <svg viewBox="0 0 140 140" className="stage-dial" role="img" aria-label={`Health score ${value} out of 100`}>
      <circle cx="70" cy="70" r={r} fill="none" stroke="#e4e2db" strokeWidth="12" />
      <circle
        cx="70"
        cy="70"
        r={r}
        fill="none"
        stroke={LIME}
        strokeWidth="12"
        strokeLinecap="round"
        strokeDasharray={c}
        strokeDashoffset={c * (1 - (value / 100) * t)}
        transform="rotate(-90 70 70)"
      />
      <text x="70" y="74" textAnchor="middle" className="stage-dial-num">
        {shown}
      </text>
      <text x="70" y="94" textAnchor="middle" className="stage-dial-lbl">
        HEALTH / 100
      </text>
    </svg>
  );
}

function DotPlot({ strip, p }) {
  const W = 300;
  const H = 118;
  const maxV = Math.ceil(strip.max);
  const x = (v) => 18 + (v / maxV) * (W - 36);
  const stacks = {};
  const dots = strip.points.map((pt, i) => {
    const key = Math.round(pt.v);
    stacks[key] = (stacks[key] || 0) + 1;
    return { ...pt, i, key, level: stacks[key] - 1 };
  });
  let oi = 0;
  const outlierRank = dots.map((d) => (d.outlier ? oi++ : -1));
  // Fit the tallest stack inside the chart: shrink spacing and dot size when needed.
  const maxStack = Math.max(...Object.values(stacks));
  const step = Math.min(9, (H - 29 - 22) / Math.max(1, maxStack - 1));
  const radius = Math.min(4, step * 0.46);
  const limitOn = seg(p, 0.55, 0.65);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="stage-dots" role="img" aria-label={`Values of ${strip.column}, outliers in red`}>
      <line x1="10" y1={H - 22} x2={W - 10} y2={H - 22} stroke="#d3d1ca" />
      {Array.from({ length: maxV + 1 }, (_, v) => (
        <text key={v} x={x(v)} y={H - 6} textAnchor="middle" className="stage-tick">
          {v}
        </text>
      ))}
      <line
        x1={x(strip.upper)}
        x2={x(strip.upper)}
        y1="6"
        y2={H - 22}
        stroke={RED}
        strokeDasharray="3 3"
        opacity={limitOn}
      />
      <text x={x(strip.upper) + 4} y="14" className="stage-tick" fill={RED} opacity={limitOn}>
        IQR limit
      </text>
      {dots.map((d) => {
        const start = 0.24 + (d.i / dots.length) * 0.26;
        const appear = easeOut(seg(p, start, start + 0.06));
        const red = d.outlier && p > 0.6 + outlierRank[d.i] * 0.02;
        return (
          <circle
            key={d.i}
            cx={x(d.key)}
            cy={H - 29 - d.level * step}
            r={radius * appear * (red ? 1.35 : 1)}
            fill={red ? RED : INK}
            opacity={red ? 1 : 0.55}
          />
        );
      })}
    </svg>
  );
}

function AnalysisVisual({ p }) {
  const a = demo.analysis;
  const warn = a.missing[0];
  const slide = easeOut(seg(p, 0.76, 0.92));
  return (
    <div className="stage-card" aria-label="Analysis preview">
      <div className="stage-card-head">
        <span className="mono">{a.dataset}</span>
        <span className="mono muted">
          {a.rows.toLocaleString()} rows · {a.columns} columns
        </span>
      </div>
      <div className="stage-analysis">
        <HealthDial value={a.health_score} p={p} />
        <div className="stage-analysis-plot">
          <p className="stage-cap mono">
            {a.strip.column.replace(/_/g, " ")} · {a.strip.outlier_count} unusual values by the IQR rule
          </p>
          <DotPlot strip={a.strip} p={p} />
        </div>
      </div>
      <div
        className="stage-warning"
        style={{ opacity: slide, transform: `translateX(${(1 - slide) * 40}px)` }}
      >
        <AlertTriangle size={16} aria-hidden="true" />
        <div>
          <strong>
            {warn.pct}% of values missing in {warn.column}
          </strong>
          <span>Fill or drop them before you model.</span>
        </div>
      </div>
    </div>
  );
}

/* ───────────── Stage 2: ask ───────────── */

function SqlVisual({ p }) {
  const s = demo.sql;
  const sqlText = formatSql(s.sql);
  const q = s.question.slice(0, Math.floor(s.question.length * seg(p, 0.02, 0.24)));
  const typedSql = sqlText.slice(0, Math.floor(sqlText.length * seg(p, 0.3, 0.6)));
  const typingQ = p < 0.26 && p > 0;
  const typingSql = p >= 0.3 && p < 0.62;
  const max = Math.max(...s.rows.map((r) => r.churn_rate_pct));
  const badge = seg(p, 0.6, 0.68);
  return (
    <div className="stage-card" aria-label="SQL preview">
      <div className="stage-card-head">
        <span className="mono">Ask in plain English</span>
        <span className="mono stage-badge" style={{ opacity: badge }}>
          <ShieldCheck size={12} aria-hidden="true" /> read-only
        </span>
      </div>
      <p className="stage-question">
        {q}
        {typingQ && <span className="stage-caret" />}
      </p>
      <pre className="stage-sql" aria-label="Generated SQL">
        {typedSql}
        {typingSql && <span className="stage-caret" />}
      </pre>
      <div className="stage-bars">
        {s.rows.map((row, i) => {
          const t = easeOut(seg(p, 0.66 + i * 0.07, 0.8 + i * 0.07));
          return (
            <div className="stage-bar-row" key={row.contract_type}>
              <span className="stage-bar-label">{row.contract_type}</span>
              <div className="stage-bar-track">
                <div
                  className="stage-bar-fill"
                  style={{
                    width: `${(row.churn_rate_pct / max) * 100 * t}%`,
                    background: i === 0 ? LIME : "#c9c7bf",
                  }}
                />
              </div>
              <span className="stage-bar-val mono">{(row.churn_rate_pct * t).toFixed(1)}%</span>
            </div>
          );
        })}
      </div>
      <p className="stage-cap mono" style={{ opacity: seg(p, 0.88, 0.96) }}>
        churn rate by contract type · ran in {s.execution_time_ms} ms
      </p>
    </div>
  );
}

/* ───────────── Stage 3: predict ───────────── */

function AutomlVisual({ p }) {
  const a = demo.automl;
  const top = a.leaderboard.slice(0, 4);
  const lo = 0.5;
  const hi = Math.max(...top.map((m) => m.score)) + 0.03;
  const win = seg(p, 0.82, 0.92);
  return (
    <div className="stage-card" aria-label="AutoML leaderboard preview">
      <div className="stage-card-head">
        <span className="mono">Predict: {a.target}</span>
        <span className="mono muted">{a.leaderboard.length} models trained</span>
      </div>
      <div className="stage-race">
        {top.map((m, i) => {
          const t = easeOut(seg(p, 0.08 + i * 0.06, 0.72 + i * 0.04));
          const champion = i === 0;
          const width = ((m.score - lo) / (hi - lo)) * 100 * t;
          return (
            <div className={`stage-race-row${champion && win > 0.5 ? " champion" : ""}`} key={m.model_name}>
              <span className="stage-race-name">
                {champion && win > 0.5 ? <Trophy size={13} aria-hidden="true" /> : null}
                {m.model_name}
              </span>
              <div className="stage-bar-track">
                <div
                  className="stage-bar-fill"
                  style={{
                    width: `${width}%`,
                    background: champion && win > 0.5 ? LIME : "#c9c7bf",
                  }}
                />
              </div>
              <span className="stage-bar-val mono">{(m.score * t).toFixed(3)}</span>
            </div>
          );
        })}
      </div>
      <p className="stage-cap mono">
        F1 score on held-out data the models never saw · axis starts at {lo.toFixed(2)}
      </p>
      <p className="stage-champion mono" style={{ opacity: win }}>
        Champion: {a.champion}
      </p>
    </div>
  );
}

/* ───────────── Stage shell ───────────── */

function Stage({ index, reduced, copy, Visual }) {
  const ref = useRef(null);
  const p = useScrollProgress(ref, reduced);
  return (
    <div className="stage" ref={ref} data-stage={index}>
      <div className="stage-sticky">
        <div className="stage-copy">
          <span className="landing-subtag">STEP 0{index}</span>
          <h3>{copy.title}</h3>
          <p>{copy.body}</p>
          {copy.cta}
          {!reduced && (
            <div className="stage-progress" aria-hidden="true">
              <div style={{ width: `${p * 100}%` }} />
            </div>
          )}
        </div>
        <div className="stage-visual">
          <Visual p={p} />
          <p className="stage-source">Real results from the built-in customer-churn sample.</p>
        </div>
      </div>
    </div>
  );
}

export default function ScrollStages({ isLoggedIn, onTry, busy }) {
  const reduced = useReducedMotion();

  const cta = (label, path) =>
    isLoggedIn ? (
      <Link to={path} className="landing-inline-cta">
        <span>{label}</span>
        <ArrowRight size={14} />
      </Link>
    ) : (
      <button type="button" className="landing-inline-cta stage-cta" onClick={onTry} disabled={busy}>
        <span>Try it with sample data</span>
        <ArrowRight size={14} />
      </button>
    );

  const stages = [
    {
      copy: {
        title: "See what is wrong with your data before it costs you.",
        body: "Upload a file and get a health score, the columns that need fixing, and the odd values hiding in your numbers. In seconds, with no setup.",
        cta: cta("Open the analysis", "/analysis"),
      },
      Visual: AnalysisVisual,
    },
    {
      copy: {
        title: "Ask in plain English. Get the answer and the SQL behind it.",
        body: "There is no query language to learn. Every answer shows the exact read-only SQL it ran, so you can check the work and trust the number.",
        cta: cta("Open the SQL analyst", "/sql"),
      },
      Visual: SqlVisual,
    },
    {
      copy: {
        title: "Predict what happens next, and see which model wins.",
        body: "CypherCorp trains several models on your data, ranks them on rows they have never seen, and tells you the winner.",
        cta: cta("Open AutoML", "/ml"),
      },
      Visual: AutomlVisual,
    },
  ];

  return (
    <section id="showcase" className={`landing-showcase-section stages${reduced ? " static" : ""}`} aria-labelledby="showcase-heading">
      <div className="landing-section-container stages-head">
        <div className="landing-section-header">
          <span className="landing-tag">HOW IT WORKS</span>
          <h2 id="showcase-heading" className="landing-section-title">
            From messy spreadsheet to decision, in three steps
          </h2>
          <p className="landing-section-sub">
            {reduced ? "Real results" : "Scroll to watch real results"} from a sample customer-churn file: what is wrong, what
            is driving it, and what to do next.
          </p>
        </div>
      </div>
      <div className="landing-section-container stages-body">
        {stages.map((s, i) => (
          <Stage key={i} index={i + 1} reduced={reduced} copy={s.copy} Visual={s.Visual} />
        ))}
      </div>
    </section>
  );
}
