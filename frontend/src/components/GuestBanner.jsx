import { useEffect, useState } from "react";
import { Clock, X } from "lucide-react";
import { getStoredUser, isGuestSession, upgradeGuest } from "../services/api";

function formatRemaining(expiresAt) {
  if (!expiresAt) return "";
  const ms = new Date(expiresAt + (expiresAt.endsWith("Z") ? "" : "Z")).getTime() - Date.now();
  if (Number.isNaN(ms)) return "";
  if (ms <= 0) return "expired";
  const mins = Math.floor(ms / 60000);
  const h = Math.floor(mins / 60);
  return h > 0 ? `${h}h ${mins % 60}m left` : `${mins}m left`;
}

/**
 * Shown only for anonymous guest sessions. Explains the privacy/expiry terms and lets
 * the guest "Save this workspace" by creating an account in place (data is kept).
 */
export default function GuestBanner() {
  const guest = isGuestSession();
  const user = getStoredUser();
  const [remaining, setRemaining] = useState(() => formatRemaining(user?.guest_expires_at));
  const [open, setOpen] = useState(false);
  const [form, setForm] = useState({ name: "", email: "", password: "" });
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!guest) return undefined;
    const id = setInterval(() => setRemaining(formatRemaining(user?.guest_expires_at)), 60000);
    return () => clearInterval(id);
  }, [guest, user?.guest_expires_at]);

  if (!guest) return null;

  const submit = async (e) => {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      await upgradeGuest(form);
      window.location.reload();
    } catch (err) {
      setError(err.response?.data?.detail || "Could not save your workspace. Please try again.");
      setBusy(false);
    }
  };

  return (
    <>
      <div className="guest-banner" role="status">
        <Clock size={14} aria-hidden="true" />
        <span>
          Guest session{remaining ? ` · ${remaining}` : ""} · your files are private and deleted
          automatically.
        </span>
        <button type="button" className="guest-banner-btn" onClick={() => setOpen(true)}>
          Save this workspace
        </button>
      </div>

      {open && (
        <div className="guest-modal-backdrop" onClick={() => setOpen(false)}>
          <form
            className="guest-modal"
            onClick={(e) => e.stopPropagation()}
            onSubmit={submit}
            aria-label="Save this workspace"
          >
            <button
              type="button"
              className="guest-modal-close"
              onClick={() => setOpen(false)}
              aria-label="Close"
            >
              <X size={16} />
            </button>
            <h3>Save this workspace</h3>
            <p>Create a free account and keep everything you have uploaded so far.</p>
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
              {busy ? "Saving…" : "Create account & keep my data"}
            </button>
          </form>
        </div>
      )}
    </>
  );
}
