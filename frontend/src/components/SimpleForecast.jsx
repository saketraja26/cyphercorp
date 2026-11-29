import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowRight, CalendarOff, RefreshCw, TrendingDown, TrendingUp, Minus } from "lucide-react";
import { getForecastCandidates, runForecast } from "../services/api";

/**
 * "What will happen next?" in plain words. Pick what to predict, how to count it and how far
 * ahead; get one sentence, a chart with a likely range, and an honest note on reliability.
 * The what-if chat below the page builds on this normal forecast.
 */

const pretty = (s) => String(s).replace(/_/g, " ");
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const num = (v) => Number(v).toLocaleString(undefined, { maximumFractionDigits: Math.abs(v) < 100 ? 1 : 0 });

function horizonOptions(historyDays) {
  const opts = [];
  if (historyDays >= 70) {
    opts.push({ key: "w4", label: "Next 4 weeks", horizon: 4, resample: "W" });
    opts.push({ key: "w8", label: "Next 8 weeks", horizon: 8, resample: "W" });
  } else {
    opts.push({ key: "d14", label: "Next 14 days", horizon: 14, resample: null });
  }
  if (historyDays >= 400) {
    opts.push({ key: "m3", label: "Next 3 months", horizon: 3, resample: "MS" });
  }
  return opts;
}

function fmtDate(iso, period) {
  const d = new Date(iso + "T00:00:00");
  if (Number.isNaN(d.getTime())) return iso;
  return period === "month"
    ? d.toLocaleDateString(undefined, { month: "short", year: "numeric" })
    : d.toLocaleDateString(undefined, { day: "numeric", month: "short" });
}

function ForecastChart({ history, forecast, period }) {
  const W = 760;
  const H = 260;
  const pad = { l: 56, r: 16, t: 14, b: 30 };
  const pts = [...history.map((p) => ({ ...p, kind: "h" })), ...forecast.map((p) => ({ ...p, kind: "f" }))];
  const ys = pts.flatMap((p) => (p.kind === "h" ? [p.value] : [p.likely_low, p.likely_high, p.predicted]));
  const lo = Math.min(0, ...ys);
  const hi = Math.max(...ys);
  const span = hi - lo || 1;
  const x = (i) => pad.l + (i / (pts.length - 1)) * (W - pad.l - pad.r);
  const y = (v) => pad.t + (1 - (v - lo) / span) * (H - pad.t - pad.b);
  const hN = history.length;
  const line = (arr, off, key) => arr.map((p, i) => `${i ? "L" : "M"}${x(off + i).toFixed(1)},${y(p[key]).toFixed(1)}`).join(" ");
  const bandTop = forecast.map((p, i) => `${i ? "L" : "M"}${x(hN + i).toFixed(1)},${y(p.likely_high).toFixed(1)}`).join(" ");
  const bandBottom = [...forecast]
    .reverse()
    .map((p, i) => `L${x(hN + forecast.length - 1 - i).toFixed(1)},${y(p.likely_low).toFixed(1)}`)
    .join(" ");
  // connect the last real point to the first forecast point so the lines meet
  const join = `M${x(hN - 1).toFixed(1)},${y(history[hN - 1].value).toFixed(1)} L${x(hN).toFixed(1)},${y(forecast[0].predicted).toFixed(1)}`;
  const ticks = [lo, lo + span / 2, hi];
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="sf-chart" role="img" aria-label="Past values and the forecast with its likely range">
      {ticks.map((t) => (
        <g key={t}>
          <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} stroke="#e4e2db" />
          <text x={pad.l - 8} y={y(t) + 4} textAnchor="end" className="sf-tick">
            {num(t)}
          </text>
        </g>
      ))}
      <path d={`${bandTop} ${bandBottom} Z`} fill="#d8ff3e" opacity="0.45" />
      <path d={line(history, 0, "value")} fill="none" stroke="#171717" strokeWidth="2" />
      <path d={join} fill="none" stroke="#171717" strokeWidth="2" strokeDasharray="4 4" opacity="0.6" />
      <path d={line(forecast, hN, "predicted")} fill="none" stroke="#6c9f42" strokeWidth="2.5" />
      <line x1={x(hN - 1)} x2={x(hN - 1)} y1={pad.t} y2={H - pad.b} stroke="#77766f" strokeDasharray="3 3" />
      <text x={x(hN - 1) - 6} y={pad.t + 10} textAnchor="end" className="sf-tick">
        Past
      </text>
      <text x={x(hN - 1) + 6} y={pad.t + 10} className="sf-tick">
        Forecast
      </text>
      <text x={pad.l} y={H - 8} className="sf-tick">
        {fmtDate(history[0].date, period)}
      </text>
      <text x={W - pad.r} y={H - 8} textAnchor="end" className="sf-tick">
        {fmtDate(forecast[forecast.length - 1].date, period)}
      </text>
      {forecast.map((p, i) => (
        <circle key={p.date} cx={x(hN + i)} cy={y(p.predicted)} r="3.5" fill="#6c9f42">
          <title>{`${fmtDate(p.date, period)}: about ${num(p.predicted)} (likely ${num(p.likely_low)} to ${num(p.likely_high)})`}</title>
        </circle>
      ))}
    </svg>
  );
}

export default function SimpleForecast({ datasetId, onChecked }) {
  const navigate = useNavigate();
  const [cand, setCand] = useState(null);
  const [loadError, setLoadError] = useState("");
  const [target, setTarget] = useState("");
  const [dateCol, setDateCol] = useState("");
  const [agg, setAgg] = useState("sum");
  const [horizonKey, setHorizonKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (!datasetId) return undefined;
    let cancelled = false;
    setCand(null);
    setResult(null);
    setError("");
    setLoadError("");
    getForecastCandidates(datasetId)
      .then((c) => {
        if (cancelled) return;
        setCand(c);
        if (onChecked) onChecked(Boolean(c.has_dates) && c.numeric_columns.length > 0);
        const t = c.recommended_target || c.numeric_columns?.[0] || "";
        setTarget(t);
        setDateCol(c.recommended_date || "");
        setAgg(c.default_aggregation?.[t] || "mean");
        setHorizonKey(horizonOptions(c.history_days || 0)[0]?.key || "");
      })
      .catch((e) => {
        if (cancelled) return;
        setLoadError(e.response?.data?.detail || "We could not look at this file.");
        if (onChecked) onChecked(false);
      });
    return () => {
      cancelled = true;
    };
  }, [datasetId]);

  const options = useMemo(() => horizonOptions(cand?.history_days || 0), [cand]);
  const chosen = options.find((o) => o.key === horizonKey) || options[0];

  const run = async () => {
    if (!chosen) return;
    setBusy(true);
    setError("");
    try {
      const res = await runForecast(datasetId, {
        target_column: target,
        date_column: dateCol,
        forecast_horizon: chosen.horizon,
        aggregation: agg,
        resample: chosen.resample,
      });
      setResult(res);
    } catch (e) {
      setResult(null);
      setError(e.response?.data?.detail || "We could not build a forecast from this file.");
    } finally {
      setBusy(false);
    }
  };

  if (loadError) {
    return (
      <section className="sf-card" aria-label="Forecast">
        <p className="sql-error-card">{loadError}</p>
      </section>
    );
  }
  if (!cand) {
    return (
      <section className="sf-card" aria-label="Forecast">
        <p className="eyebrow">LOOKING AT YOUR FILE...</p>
      </section>
    );
  }

  if (!cand.has_dates || cand.numeric_columns.length === 0) {
    return (
      <section className="sf-card sf-empty" aria-label="Forecast">
        <CalendarOff size={26} aria-hidden="true" />
        <div>
          <h2>This file cannot be forecast yet</h2>
          <p>
            {cand.has_dates
              ? "We could not find a column of numbers to predict."
              : "A forecast needs a date on each row (for example, the order date), and we could not find one in this file."}
          </p>
          <button type="button" className="secondary-button" onClick={() => navigate("/datasets")}>
            Pick another file <ArrowRight size={14} />
          </button>
        </div>
      </section>
    );
  }

  const s = result?.summary;
  const Dir = s?.direction === "up" ? TrendingUp : s?.direction === "down" ? TrendingDown : Minus;
  const label = pretty(result?.target_column || target);
  const verb = s ? (s.direction === "flat" ? "to stay about the same" : `to go ${s.direction} by about ${Math.abs(s.change_pct)}%`) : "";
  const per = s ? `${s.periods} ${s.period}${s.periods === 1 ? "" : "s"}` : "";
  const lastCount = result ? Math.min(result.historical_points.length, 52) : 0;
  const history = result ? result.historical_points.slice(-lastCount) : [];
  const forecastPts = result ? result.forecast_points : [];
  const peak = result?.insights?.peak_forecast;
  const low = result?.insights?.lowest_forecast;

  return (
    <section className="sf-card" aria-label="Forecast">
      <div className="sf-head">
        <p className="eyebrow">YOUR FORECAST</p>
        <h2>What will happen next?</h2>
        <p>Pick what to predict. We look at your history and show where it is heading.</p>
      </div>

      <div className="sf-controls">
        <label>
          <span>What do you want to predict?</span>
          <select
            className="studio-select"
            value={target}
            onChange={(e) => {
              setTarget(e.target.value);
              setAgg(cand.default_aggregation?.[e.target.value] || "mean");
              setResult(null);
            }}
          >
            {cand.numeric_columns.map((c) => (
              <option key={c} value={c}>
                {cap(pretty(c))}
              </option>
            ))}
          </select>
        </label>

        <label>
          <span>How should we count it?</span>
          <select
            className="studio-select"
            value={agg}
            onChange={(e) => {
              setAgg(e.target.value);
              setResult(null);
            }}
          >
            <option value="sum">Add it up (totals, like revenue or units sold)</option>
            <option value="mean">Average it (like price or a score)</option>
          </select>
        </label>

        <label>
          <span>How far ahead?</span>
          <select
            className="studio-select"
            value={chosen?.key || ""}
            onChange={(e) => {
              setHorizonKey(e.target.value);
              setResult(null);
            }}
          >
            {options.map((o) => (
              <option key={o.key} value={o.key}>
                {o.label}
              </option>
            ))}
          </select>
        </label>

        {cand.date_columns.length > 1 && (
          <label>
            <span>Which column has the dates?</span>
            <select className="studio-select" value={dateCol} onChange={(e) => setDateCol(e.target.value)}>
              {cand.date_columns.map((c) => (
                <option key={c} value={c}>
                  {cap(pretty(c))}
                </option>
              ))}
            </select>
          </label>
        )}

        <button type="button" className="primary-button sf-run" onClick={run} disabled={busy || !target || !chosen}>
          {busy ? (
            <>
              <RefreshCw size={15} className="animate-spin" /> Working it out...
            </>
          ) : (
            "Show my forecast"
          )}
        </button>
      </div>

      {error && (
        <p role="alert" className="sf-error">
          {error}
        </p>
      )}

      {s && (
        <div className="sf-result">
          <div className={`sf-headline ${s.direction}`}>
            <Dir size={26} aria-hidden="true" />
            <p>
              <strong>{cap(label)}</strong> is expected {verb} over the next {per}: about <strong>{num(s.forecast_value)}</strong>{" "}
              compared with {num(s.recent_value)} in the last {per}.
            </p>
          </div>

          <ForecastChart history={history} forecast={forecastPts} period={s.period} />
          <p className="sf-legend">
            <span className="sf-key past" /> What happened <span className="sf-key fc" /> What we expect{" "}
            <span className="sf-key band" /> Likely range
          </p>

          <div className="sf-stats">
            <div>
              <span>Expected, next {per}</span>
              <strong>{num(s.forecast_value)}</strong>
              <em>
                likely between {num(s.forecast_low)} and {num(s.forecast_high)}
              </em>
            </div>
            <div>
              <span>Last {per}</span>
              <strong>{num(s.recent_value)}</strong>
              <em>what actually happened</em>
            </div>
            {peak && (
              <div>
                <span>Highest {s.period} ahead</span>
                <strong>{fmtDate(peak.date, s.period)}</strong>
                <em>about {num(peak.predicted)}</em>
              </div>
            )}
            {low && (
              <div>
                <span>Quietest {s.period} ahead</span>
                <strong>{fmtDate(low.date, s.period)}</strong>
                <em>about {num(low.predicted)}</em>
              </div>
            )}
          </div>

          <div className={`sf-reliability ${s.reliability.label.replace(/\s+/g, "-").toLowerCase()}`}>
            <strong>How much to trust this: {s.reliability.label}</strong>
            <span>{s.reliability.note}</span>
          </div>
          {result.unreadable_date_rows > 0 && (
            <p className="sf-error" role="status">
              We could not read the date on {result.unreadable_date_rows.toLocaleString()} row
              {result.unreadable_date_rows === 1 ? "" : "s"}, so {result.unreadable_date_rows === 1 ? "it was" : "they were"} left out of this forecast.
              Check those dates in your file if the numbers look low.
            </p>
          )}
          <p className="sf-fine">
            This is an estimate from your past numbers. It cannot know about one-off events such as a promotion, a price change or a
            shop closing. Use the what-if box below to test those.
          </p>
        </div>
      )}
    </section>
  );
}
