import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { AlertTriangle, ArrowUpRight, Lightbulb, MessageSquare, TrendingUp, Zap } from "lucide-react";
import { getInsightsFeed } from "../services/api";

const ICONS = {
  segment: Zap,
  group: Lightbulb,
  trend: TrendingUp,
  correlation: Lightbulb,
  quality: AlertTriangle,
};

/**
 * Auto-generated findings for the user's latest dataset, in plain language. Business
 * findings lead; each can be followed up by asking about it or acting on it.
 */
export default function InsightsFeed({ refreshKey }) {
  const navigate = useNavigate();
  const [feed, setFeed] = useState(null);

  useEffect(() => {
    let cancelled = false;
    getInsightsFeed()
      .then((data) => {
        if (!cancelled) setFeed(data);
      })
      .catch(() => {
        if (!cancelled) setFeed(null);
      });
    return () => {
      cancelled = true;
    };
  }, [refreshKey]);

  if (!feed || feed.insights.length === 0) return null;

  return (
    <section className="insights-feed" aria-label="Insights feed">
      <div className="section-heading">
        <div>
          <p className="eyebrow">INSIGHTS FEED</p>
          <h2>What we found in {feed.dataset_name}</h2>
        </div>
        <span className="mono">{String(feed.insights.length).padStart(2, "0")} FINDINGS</span>
      </div>

      <ul className="insight-list">
        {feed.insights.map((item) => {
          const Icon = ICONS[item.kind] || Lightbulb;
          return (
            <li key={item.id} className={`insight-item ${item.severity}`}>
              <span className="insight-icon" aria-hidden="true">
                <Icon size={16} />
              </span>

              <div className="insight-body">
                <h3>{item.title}</h3>
                <p>{item.detail}</p>
                <div className="insight-actions">
                  {item.question && (
                    <button
                      type="button"
                      className="text-button"
                      onClick={() =>
                        navigate(`/sql/${feed.dataset_id}?q=${encodeURIComponent(item.question)}`)
                      }
                    >
                      <MessageSquare size={13} />
                      Ask about this
                    </button>
                  )}
                  <button type="button" className="text-button" onClick={() => navigate(item.cta_path)}>
                    {item.cta_label}
                    <ArrowUpRight size={13} />
                  </button>
                </div>
              </div>

              <span className="insight-metric mono">{item.metric}</span>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
