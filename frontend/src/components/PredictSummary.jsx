import { CheckCircle, HelpCircle, TrendingDown, TrendingUp } from "lucide-react";

/**
 * Plain-language read-out of a trained model: how good is it compared with just guessing,
 * and which factors matter most. Every figure comes from the real training result.
 */

const pretty = (s) => String(s).replace(/_/g, " ");
const pct = (v, d = 0) => `${(v * 100).toFixed(d)}%`;
const fmt = (v) => Number(v).toLocaleString(undefined, { maximumFractionDigits: Math.abs(v) < 100 ? 1 : 0 });

/** Turn "contract_type_Month-to-month" back into a readable factor using the raw column names. */
function describeFeature(name, rawFeatures) {
  const cats = (rawFeatures || []).filter((f) => f.type === "categorical");
  for (const c of cats) {
    if (name.startsWith(`${c.name}_`)) return { label: pretty(c.name), level: name.slice(c.name.length + 1) };
  }
  return { label: pretty(name), level: null };
}

function verdictFor(result, best) {
  const target = pretty(result.target_column);
  if (result.problem_type === "classification") {
    const acc = best?.accuracy;
    const base = result.baseline_accuracy;
    if (acc == null || base == null) return null;
    const delta = acc - base;
    const guess = `Always guessing the most common answer would be right ${pct(base)} of the time.`;
    const headline = `On cases it has not seen before, it is right about ${pct(acc)} of the time.`;
    if (delta >= 0.1) return { tone: "good", title: "This works well", headline, note: `${guess} This is clearly better.` };
    if (delta >= 0.03)
      return { tone: "fair", title: "This helps, but it is not perfect", headline, note: `${guess} This is somewhat better, so treat it as a guide, not a guarantee.` };
    return {
      tone: "weak",
      title: "Not much better than guessing",
      headline,
      note: `${guess} There may not be enough in this data to predict ${target} reliably. More rows or more detail per row could help.`,
    };
  }
  const r2 = best?.r2_score;
  if (r2 == null) return null;
  const mean = result.target_mean;
  const mae = best?.mae;
  const off =
    mae != null
      ? `A typical estimate is off by about ${fmt(mae)}${mean ? ` (${Math.round((mae / Math.abs(mean)) * 100)}% of a typical ${target})` : ""}.`
      : "";
  const headline = `It explains about ${Math.max(0, Math.round(r2 * 100))}% of the ups and downs in ${target}.`;
  if (r2 >= 0.7) return { tone: "good", title: "This works well", headline, note: off };
  if (r2 >= 0.4) return { tone: "fair", title: "This helps, but it is not perfect", headline, note: `${off} Treat it as a guide.` };
  return { tone: "weak", title: "A lot is left unexplained", headline, note: `${off} What drives ${target} may not be in this data.` };
}

function caught(result, best) {
  const cm = best?.confusion_matrix;
  const classes = result.target_classes || [];
  if (!cm || classes.length !== cm.length) return null;
  // the rarer outcome is usually the one that matters (customers who leave, orders that fail...)
  const totals = cm.map((row) => row.reduce((a, b) => a + b, 0));
  const idx = totals.indexOf(Math.min(...totals));
  if (!totals[idx]) return null;
  return { cls: classes[idx], hit: cm[idx][idx], total: totals[idx] };
}

export default function PredictSummary({ result }) {
  const best = (result.leaderboard || []).find((m) => m.model_name === result.best_model_name) || result.leaderboard?.[0];
  const verdict = verdictFor(result, best);
  const found = result.problem_type === "classification" ? caught(result, best) : null;
  const focus = (result.target_classes || []).slice(-1)[0];
  const target = pretty(result.target_column);

  const drivers = (result.feature_attribution || result.feature_importance || [])
    .filter((f) => Number(f.importance || 0) > 0)
    .slice(0, 4)
    .map((f) => {
      const name = f.feature || f.name;
      const { label, level } = describeFeature(name, result.raw_features);
      const up = f.direction === "positive";
      const down = f.direction === "negative";
      const effect =
        result.problem_type === "classification"
          ? `${up ? "more" : "less"} likely to be "${focus}"`
          : up
            ? `higher ${target}`
            : `lower ${target}`;
      const phrase = !up && !down ? null : level ? `${label}: ${level} means ${effect}` : `A higher ${label} means ${effect}`;
      return { name, label: level ? `${label}: ${level}` : label, importance: Number(f.importance), phrase, up, down };
    });
  const max = Math.max(1, ...drivers.map((d) => d.importance));

  if (!verdict && drivers.length === 0) return null;
  const Icon = verdict?.tone === "good" ? CheckCircle : HelpCircle;

  return (
    <div className="ps-card">
      {verdict && (
        <div className={`ps-verdict ${verdict.tone}`}>
          <Icon size={26} aria-hidden="true" />
          <div>
            <h3>{verdict.title}</h3>
            <p className="ps-head">{verdict.headline}</p>
            {found && (
              <p>
                Of the {found.total.toLocaleString()} cases that really were "{found.cls}", it spotted {found.hit.toLocaleString()} (
                {Math.round((found.hit / found.total) * 100)}%).
              </p>
            )}
            {verdict.note && <p className="ps-note">{verdict.note}</p>}
          </div>
        </div>
      )}

      {drivers.length > 0 && (
        <div className="ps-drivers">
          <h3>What matters most for {target}</h3>
          <ul>
            {drivers.map((d) => (
              <li key={d.name}>
                <div className="ps-driver-top">
                  <strong>{d.label}</strong>
                  {d.up && <TrendingUp size={14} aria-hidden="true" />}
                  {d.down && <TrendingDown size={14} aria-hidden="true" />}
                </div>
                <div className="ps-bar" aria-hidden="true">
                  <div style={{ width: `${(d.importance / max) * 100}%` }} />
                </div>
                {d.phrase && <span>{d.phrase}</span>}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
