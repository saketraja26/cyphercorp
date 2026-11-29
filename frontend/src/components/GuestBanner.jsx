import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Info, X } from "lucide-react";
import { getGuestPolicy, isGuestSession, upgradeGuest } from "../services/api";

/**
 * Shown only while someone is using the app without an account. It says plainly that nothing is kept, and
 * offers to keep it: "Save my work" turns this session into an account without losing the files, and
 * "Sign in" is for people who already have one.
 */
export default function GuestBanner() {
  const guest = isGuestSession();
  const [idleMinutes, setIdleMinutes] = useState(60);
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState({ name: "", email: "", password: "" });
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!guest) return undefined;
    let cancelled = false;
    getGuestPolicy()
      .then((p) => !cancelled && p.idle_minutes && setIdleMinutes(p.idle_minutes))
      .catch(() => {
        // keep the default wording
      });
    return () => {
      cancelled = true;
    };
  }, [guest]);

  if (!guest) return null;

  const submit = async (e) => {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      await upgradeGuest(form);
      window.location.reload();
    } catch (err) {
      setError(err.response?.data?.detail || "Could not save your work. Please try again.");
      setBusy(false);
    }
  };

  return (
    <>
      <div className="guest-banner" role="status">
        <Info size={14} aria-hidden="true" />
        <span>
          You are using CypherCorp without an account, so nothing is kept. Your files are removed when you close this tab, or after{" "}
          {idleMinutes} minutes without activity.
        </span>
        <span className="guest-banner-actions">
          <button type="button" className="guest-banner-btn" onClick={() => setOpen(true)}>
            Save my work
          </button>
          <Link to="/login" className="guest-banner-link">
            Sign in
          </Link>
        </span>
      </div>

      {open && (
        <div className="guest-modal-backdrop" onClick={() => setOpen(false)}>
          <form className="guest-modal" onClick={(e) => e.stopPropagation()} onSubmit={submit} aria-label="Save my work">
            <button type="button" className="guest-modal-close" onClick={() => setOpen(false)} aria-label="Close">
              <X size={16} />
            </button>
            <h3>Keep your files and history</h3>
            <p>Create a free account and everything you have done so far is saved. Next time, just sign in.</p>
            <input
              placeholder="Name"
              value={form.name}
              onChange={(e) => setForm({ ...form, name: e.target.value })}
              required
              minLength={2}
            />
            <input
              type="email"
              placeholder="Email"
              value={form.email}
              onChange={(e) => setForm({ ...form, email: e.target.value })}
              required
            />
            <input
              type="password"
              placeholder="Password (min 6 characters)"
              value={form.password}
              onChange={(e) => setForm({ ...form, password: e.target.value })}
              required
              minLength={6}
            />
            {error && <div className="guest-modal-error">{error}</div>}
            <button type="submit" className="guest-banner-btn guest-modal-submit" disabled={busy}>
              {busy ? "Saving..." : "Create account and keep my work"}
            </button>
          </form>
        </div>
      )}
    </>
  );
}
