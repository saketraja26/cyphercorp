import { useEffect, useState } from "react";
import { Eye, Lock, ShieldCheck, Timer } from "lucide-react";
import { getGuestPolicy } from "../services/api";

// Shown until the live policy loads (or if the API is unreachable). Keep in step with
// the defaults in backend/app/config.py.
const FALLBACK = { enabled: true, idle_minutes: 60, session_hours: 24, max_file_mb: 10, max_rows: 100000, max_datasets: 8 };

/**
 * Plain-language trust section. Every claim here is something the code does; guest limits
 * come from the live API so the page cannot drift from the real settings.
 */
export default function TrustSection() {
  const [policy, setPolicy] = useState(FALLBACK);

  useEffect(() => {
    let cancelled = false;
    getGuestPolicy()
      .then((p) => {
        if (!cancelled) setPolicy(p);
      })
      .catch(() => {
        // keep the fallback
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const idle = policy.idle_minutes;
  const idleText = idle % 60 === 0 ? `${idle / 60} hour${idle === 60 ? "" : "s"}` : `${idle} minutes`;

  const cards = [
    {
      Icon: Lock,
      title: "Your data is yours alone",
      body: "Every file is stored under your own account, and every request is checked against it. Other people's sessions cannot see your datasets.",
    },
    {
      Icon: Timer,
      title: "Guest data is temporary",
      body: policy.enabled
        ? `You do not need an account. Without one, nothing is kept: closing the tab ends your session, and anything left behind is deleted automatically after ${idleText} of inactivity. Guests can upload files up to ${policy.max_file_mb} MB and ${policy.max_rows.toLocaleString()} rows. Create an account only if you want to keep your files and history.`
        : "Guest sessions are switched off right now. Create a free account to get started.",
    },
    {
      Icon: ShieldCheck,
      title: "Questions can only read",
      body: "Plain-English questions become SELECT queries only. Anything that would change or delete data is rejected before it runs, and every answer shows its SQL.",
    },
    {
      Icon: Eye,
      title: "What the AI sees",
      body: "To write summaries and turn questions into SQL, we send column names, summary statistics and a few sample rows to an AI provider. Your full file is never sent. Cleaning, SQL and model training run on our servers.",
    },
  ];

  return (
    <section id="trust" className="trust-section" aria-labelledby="trust-heading">
      <div className="landing-section-container">
        <div className="landing-section-header">
          <span className="landing-tag">TRUST</span>
          <h2 id="trust-heading" className="landing-section-title">
            What happens to your data
          </h2>
          <p className="landing-section-sub">In plain language, with no fine print.</p>
        </div>

        <div className="trust-grid">
          {cards.map(({ Icon, title, body }) => (
            <article className="trust-card" key={title}>
              <span className="trust-icon" aria-hidden="true">
                <Icon size={18} />
              </span>
              <h3>{title}</h3>
              <p>{body}</p>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
