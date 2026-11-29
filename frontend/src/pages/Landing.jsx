import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Sparkles,
  BarChart3,
  Terminal,
  Brain,
  ShieldCheck,
  Zap,
  ArrowRight,
  CheckCircle2,
  Database,
  Layers,
  Activity,
  ChevronDown,
  TrendingUp,
  Cpu,
  Lock,
  Search,
  ExternalLink,
  Code2,
  LayoutDashboard,
  Menu,
  X,
} from "lucide-react";
import SEOHead from "../components/SEOHead";
import HeroCellGrid from "../components/HeroCellGrid";
import ScrollStages from "../components/ScrollStages";
import AudienceTabs from "../components/AudienceTabs";
import TrustSection from "../components/TrustSection";
import { startGuestSession, loadSample, getAccessToken } from "../services/api";

export default function Landing() {
  const navigate = useNavigate();
  const [openFaq, setOpenFaq] = useState(null);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [isLoggedIn] = useState(() => !!getAccessToken());
  const [guestBusy, setGuestBusy] = useState(false);
  const [sessionExpired] = useState(() => new URLSearchParams(window.location.search).get("session") === "expired");
  const [guestError, setGuestError] = useState("");

  // arg: true (default) opens the churn sample in the analysis; false lands on uploads;
  // an audience example ({ sample, question }) opens that sample in the SQL analyst with the
  // question already filled in.
  const tryAsGuest = async (arg = true) => {
    setGuestError("");
    setGuestBusy(true);
    try {
      await startGuestSession();
    } catch (err) {
      setGuestError(
        err.response?.data?.detail || "Could not start a guest session. Please try again."
      );
      setGuestBusy(false);
      return;
    }
    if (arg) {
      try {
        const example = typeof arg === "object" ? arg : null;
        const { dataset_id: datasetId } = await loadSample(example ? example.sample : "churn");
        navigate(
          example
            ? `/sql/${datasetId}?q=${encodeURIComponent(example.question)}`
            : `/analysis/${datasetId}`
        );
        return;
      } catch {
        // Fall through: the guest session works, they can pick a sample or upload.
      }
    }
    navigate("/datasets");
  };

  const toggleFaq = (index) => {
    setOpenFaq(openFaq === index ? null : index);
  };

  const faqs = [
    {
      q: "What is CypherCorp AI Data Studio?",
      a: "CypherCorp is a next-generation AI Data Intelligence platform that unifies automated exploratory data analysis (EDA), natural language to SQL translation, and multi-model AutoML benchmarking into a single, tenant-isolated workspace.",
    },
    {
      q: "How does the Automated EDA Engine calculate Data Health Scores?",
      a: "The Automated EDA engine scans your dataset for completeness, statistical distributions, missing values, skewness, and interquartile range (IQR) anomalies to generate a composite Data Health Score from 0 to 100 with actionable data cleansing suggestions.",
    },
    {
      q: "Can I query datasets in plain English without knowing SQL?",
      a: "Yes! The Natural Language SQL Analyst converts conversational English questions into deterministic, read-only SQL queries with step-by-step logic explainers to ensure 100% transparent and reliable data analytics without hallucinations.",
    },
    {
      q: "Which Machine Learning algorithms does AutoML Studio support?",
      a: "CypherCorp benchmarks industry-standard algorithms including Random Forest, Gradient Boosting, Linear/Ridge Regression, and Decision Trees. It handles automated feature preprocessing, hyperparameter optimization, and delivers an interactive leaderboard with instant live inference.",
    },
    {
      q: "How is my dataset kept secure and isolated?",
      a: "CypherCorp enforces strict per-user tenant isolation with JWT authentication, isolated file paths (`uploads/{user_id}/`), sandboxed query execution, and zero cross-tenant data sharing.",
    },
    {
      q: "What file formats can I upload and analyze?",
      a: "You can upload CSV datasets of any dimension. The platform automatically detects column data types, parses headers, normalizes missing values, and prepares data for both statistical profiling and ML training.",
    },
  ];

  return (
    <div className="landing-page">
      <SEOHead
        title="Your spreadsheet has a story. Find it in 30 seconds."
        description="Drop in a spreadsheet and get the story in 30 seconds: what is wrong, what is surprising, and what to do. No sign-up needed. Ask questions in plain English and predict what comes next."
        keywords="AI data analysis, automated EDA, natural language SQL, AutoML studio, exploratory data analysis, machine learning benchmarking, data health score, correlation matrix, scikit-learn models, SQL query generator, CSV statistical profiler"
        canonicalUrl="https://www.cyphercorp.in/"
      />

      {/* 1. SEMANTIC PUBLIC HEADER / NAVIGATION */}
      <header className="landing-nav" role="banner">
        <div className="landing-nav-container">
          <Link to="/" className="landing-brand" aria-label="CypherCorp Home">
            <img
              src="/CYPHERCORP Logo_light_bg.png"
              alt="CypherCorp"
              className="landing-full-brand-logo"
            />
            <span className="landing-badge">AI STUDIO</span>
          </Link>

          <nav className="landing-nav-links desktop-nav" aria-label="Primary Navigation">
            <a href="#features" className="landing-nav-link">Features</a>
            <a href="#showcase" className="landing-nav-link">Capabilities</a>
            <a href="#leaderboard" className="landing-nav-link">AutoML</a>
            <a href="#faq" className="landing-nav-link">FAQ</a>
          </nav>

          <div className="landing-nav-actions desktop-actions">
            {isLoggedIn ? (
              <Link to="/dashboard" className="landing-btn-primary">
                <LayoutDashboard size={15} />
                <span>Launch Workspace</span>
                <ArrowRight size={14} />
              </Link>
            ) : (
              <>
                <Link to="/login" className="landing-btn-secondary">
                  Sign In
                </Link>
                <button type="button" className="landing-btn-primary" onClick={() => tryAsGuest(true)} disabled={guestBusy}>
                  <span>Try it free</span>
                  <ArrowRight size={14} />
                </button>
              </>
            )}
          </div>

          {/* Mobile Right Controls: Quick CTA + Hamburger Toggle */}
          <div className="landing-mobile-nav-right">
            {isLoggedIn ? (
              <Link to="/dashboard" className="landing-btn-primary landing-btn-mobile-quick">
                <span>Launch</span>
                <ArrowRight size={13} />
              </Link>
            ) : (
              <button
                type="button"
                className="landing-btn-primary landing-btn-mobile-quick"
                onClick={() => tryAsGuest(true)}
                disabled={guestBusy}
              >
                <span>Try free</span>
                <ArrowRight size={13} />
              </button>
            )}
            <button
              className="landing-mobile-menu-btn"
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              aria-label={mobileMenuOpen ? "Close navigation menu" : "Open navigation menu"}
              aria-expanded={mobileMenuOpen}
            >
              {mobileMenuOpen ? <X size={20} /> : <Menu size={20} />}
            </button>
          </div>
        </div>

        {/* Mobile Dropdown Drawer */}
        {mobileMenuOpen && (
          <div className="landing-mobile-dropdown">
            <nav className="landing-mobile-nav-links" aria-label="Mobile Navigation">
              <a
                href="#features"
                className="landing-mobile-nav-link"
                onClick={() => setMobileMenuOpen(false)}
              >
                Features
              </a>
              <a
                href="#showcase"
                className="landing-mobile-nav-link"
                onClick={() => setMobileMenuOpen(false)}
              >
                Capabilities
              </a>
              <a
                href="#leaderboard"
                className="landing-mobile-nav-link"
                onClick={() => setMobileMenuOpen(false)}
              >
                AutoML Benchmarks
              </a>
              <a
                href="#faq"
                className="landing-mobile-nav-link"
                onClick={() => setMobileMenuOpen(false)}
              >
                FAQ
              </a>
            </nav>

            <div className="landing-mobile-menu-actions">
              {isLoggedIn ? (
                <Link
                  to="/dashboard"
                  className="landing-btn-primary mobile-full-btn"
                  onClick={() => setMobileMenuOpen(false)}
                >
                  <LayoutDashboard size={16} />
                  <span>Launch Workspace</span>
                  <ArrowRight size={14} />
                </Link>
              ) : (
                <>
                  <Link
                    to="/login"
                    className="landing-btn-secondary mobile-full-btn"
                    onClick={() => setMobileMenuOpen(false)}
                  >
                    Sign In
                  </Link>
                  <button
                    type="button"
                    className="landing-btn-primary mobile-full-btn"
                    onClick={() => {
                      setMobileMenuOpen(false);
                      tryAsGuest(true);
                    }}
                    disabled={guestBusy}
                  >
                    <span>Try it free, no sign-up</span>
                    <ArrowRight size={14} />
                  </button>
                </>
              )}
            </div>
          </div>
        )}
      </header>

      {/* 2. HERO SECTION */}
      <main>
        <section className="landing-hero" aria-labelledby="hero-heading">
          <HeroCellGrid />
          <div className="landing-hero-container">
            <div className="landing-pill">
              <Sparkles size={14} />
              <span>Understand · Ask · Predict</span>
            </div>

            {sessionExpired && (
              <p role="status" className="landing-notice">
                Your guest session ended, so the files from it were removed. Start a new one below, or create a free account to keep
                your work next time.
              </p>
            )}

            <h1 id="hero-heading" className="landing-hero-title">
              Your spreadsheet has a story. Find it in 30&nbsp;seconds.
            </h1>

            <p className="landing-hero-sub">
              Drop in a spreadsheet. Get the story: what is wrong, what is surprising, and what to do
              about it. Then ask questions in plain English and predict what comes next, with no
              sign-up and no code.
            </p>

            <div className="landing-hero-ctas">
              {isLoggedIn ? (
                <Link to="/dashboard" className="landing-cta-btn-primary">
                  <LayoutDashboard size={16} />
                  <span>Enter Workspace Dashboard</span>
                  <ArrowRight size={16} />
                </Link>
              ) : (
                <button
                  type="button"
                  className="landing-cta-btn-primary"
                  onClick={() => tryAsGuest(true)}
                  disabled={guestBusy}
                >
                  <span>{guestBusy ? "Opening your workspace…" : "Try with sample data"}</span>
                  <ArrowRight size={16} />
                </button>
              )}
              <a href="#showcase" className="landing-cta-btn-secondary">
                <Activity size={16} />
                <span>See how it works</span>
              </a>
            </div>
            {!isLoggedIn && (
              <p className="landing-guest-alt">
                No sign-up needed.{" "}
                <button type="button" onClick={() => tryAsGuest(false)} disabled={guestBusy}>
                  Or upload your own file
                </button>
              </p>
            )}
            {guestError && (
              <p role="alert" className="landing-guest-error">
                {guestError}
              </p>
            )}

            {/* Quick Metrics Bar */}
            <div className="landing-hero-stats">
              <div className="landing-stat-item">
                <div className="landing-stat-val">No sign-up</div>
                <div className="landing-stat-lbl">Start in one click</div>
              </div>
              <div className="landing-stat-divider" />
              <div className="landing-stat-item">
                <div className="landing-stat-val">~30 sec</div>
                <div className="landing-stat-lbl">To your first insight</div>
              </div>
              <div className="landing-stat-divider" />
              <div className="landing-stat-item">
                <div className="landing-stat-val">Plain English</div>
                <div className="landing-stat-lbl">Ask, no SQL needed</div>
              </div>
              <div className="landing-stat-divider" />
              <div className="landing-stat-item">
                <div className="landing-stat-val">Not kept</div>
                <div className="landing-stat-lbl">Gone when you close the tab</div>
              </div>
            </div>
          </div>
        </section>

        {/* 3. CORE VALUE PILLARS SECTION */}
        <section id="features" className="landing-pillars-section" aria-labelledby="pillars-heading">
          <div className="landing-section-container">
            <div className="landing-section-header">
              <span className="landing-tag">CORE CAPABILITIES</span>
              <h2 id="pillars-heading" className="landing-section-title">
                Everything you need to turn raw data into deployed intelligence
              </h2>
              <p className="landing-section-sub">
                Designed for data scientists, product teams, and business analysts who need accurate answers fast.
              </p>
            </div>

            <div className="landing-pillars-grid">
              {/* Pillar 1 */}
              <article className="landing-pillar-card">
                <div className="landing-pillar-icon-wrap" style={{ background: "#e8f5e9", color: "#2e7d32" }}>
                  <BarChart3 size={24} />
                </div>
                <h3 className="landing-pillar-title">Automated EDA Engine</h3>
                <p className="landing-pillar-desc">
                  Instant statistical summaries, missingness detection, Pearson correlation heatmaps,
                  IQR outlier identification, and composite data health scoring with zero setup.
                </p>
                <ul className="landing-pillar-list">
                  <li><CheckCircle2 size={14} color="#2e7d32" /> Data Health Score (0-100)</li>
                  <li><CheckCircle2 size={14} color="#2e7d32" /> High Correlation Warnings</li>
                  <li><CheckCircle2 size={14} color="#2e7d32" /> IQR Anomaly Outlier Detection</li>
                </ul>
              </article>

              {/* Pillar 2 */}
              <article className="landing-pillar-card">
                <div className="landing-pillar-icon-wrap" style={{ background: "#e0f2fe", color: "#0284c7" }}>
                  <Terminal size={24} />
                </div>
                <h3 className="landing-pillar-title">Natural Language SQL Analyst</h3>
                <p className="landing-pillar-desc">
                  Ask questions in plain conversational English. Get optimized, deterministic SQL queries with
                  step-by-step logic explainers and live result grids.
                </p>
                <ul className="landing-pillar-list">
                  <li><CheckCircle2 size={14} color="#0284c7" /> Safe Read-Only Execution</li>
                  <li><CheckCircle2 size={14} color="#0284c7" /> Zero-Hallucination Explanations</li>
                  <li><CheckCircle2 size={14} color="#0284c7" /> Instant CSV Data Export</li>
                </ul>
              </article>

              {/* Pillar 3 */}
              <article className="landing-pillar-card">
                <div className="landing-pillar-icon-wrap" style={{ background: "#f3e8ff", color: "#9333ea" }}>
                  <Brain size={24} />
                </div>
                <h3 className="landing-pillar-title">Multi-Model AutoML Studio</h3>
                <p className="landing-pillar-desc">
                  Automated feature encoding, training, and benchmarking across Random Forest, Gradient Boosting,
                  Ridge, and Decision Trees with a real-time live inference sandbox.
                </p>
                <ul className="landing-pillar-list">
                  <li><CheckCircle2 size={14} color="#9333ea" /> Leaderboard Ranking (R² &amp; MSE)</li>
                  <li><CheckCircle2 size={14} color="#9333ea" /> Auto Missing Value Imputation</li>
                  <li><CheckCircle2 size={14} color="#9333ea" /> Live Single-Click Model Predictor</li>
                </ul>
              </article>

              {/* Pillar 4 */}
              <article className="landing-pillar-card">
                <div className="landing-pillar-icon-wrap" style={{ background: "#fef3c7", color: "#d97706" }}>
                  <ShieldCheck size={24} />
                </div>
                <h3 className="landing-pillar-title">Enterprise Security &amp; Tenant Isolation</h3>
                <p className="landing-pillar-desc">
                  Strict JWT authentication, per-user isolated dataset directory storage,
                  sandboxed execution pipelines, and zero cross-tenant data contamination.
                </p>
                <ul className="landing-pillar-list">
                  <li><CheckCircle2 size={14} color="#d97706" /> Per-Tenant File Storage</li>
                  <li><CheckCircle2 size={14} color="#d97706" /> Secure JWT Session Tokens</li>
                  <li><CheckCircle2 size={14} color="#d97706" /> Complete Data Privacy</li>
                </ul>
              </article>
            </div>
          </div>
        </section>

        {/* 4. SCROLL STAGES: understand, ask, predict (real results from the churn sample) */}
        <ScrollStages isLoggedIn={isLoggedIn} onTry={() => tryAsGuest(true)} busy={guestBusy} />

        {/* 5. WHO IT IS FOR: Founder / Analyst / Student, with real example answers */}
        <AudienceTabs
          isLoggedIn={isLoggedIn}
          onTry={(example) => tryAsGuest(example)}
          busy={guestBusy}
          error={guestError}
        />

        {/* 6. TRUST: how data is isolated, what the AI sees, when guest data is deleted */}
        <TrustSection />

        {/* 5. FREQUENTLY ASKED QUESTIONS (SCHEMA.ORG ALIGNED) */}
        <section id="faq" className="landing-faq-section" aria-labelledby="faq-heading">
          <div className="landing-section-container">
            <div className="landing-section-header">
              <span className="landing-tag">FREQUENTLY ASKED QUESTIONS</span>
              <h2 id="faq-heading" className="landing-section-title">
                Everything You Need to Know About CypherCorp
              </h2>
              <p className="landing-section-sub">
                Clear answers regarding security, automated EDA, SQL querying, and machine learning models.
              </p>
            </div>

            <div className="landing-faq-list">
              {faqs.map((faq, idx) => (
                <article key={idx} className={`landing-faq-item ${openFaq === idx ? "open" : ""}`}>
                  <button
                    className="landing-faq-question"
                    onClick={() => toggleFaq(idx)}
                    aria-expanded={openFaq === idx}
                  >
                    <span>{faq.q}</span>
                    <ChevronDown
                      size={18}
                      className={`faq-chevron ${openFaq === idx ? "rotate" : ""}`}
                    />
                  </button>
                  {openFaq === idx && (
                    <div className="landing-faq-answer">
                      <p>{faq.a}</p>
                    </div>
                  )}
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* 6. CALL TO ACTION SECTION */}
        <section className="landing-cta-banner" aria-labelledby="cta-heading">
          <div className="landing-cta-box">
            <h2 id="cta-heading" className="landing-cta-title">
              Ready to Accelerate Your Data Intelligence?
            </h2>
            <p className="landing-cta-sub">
              Upload your first dataset in seconds and unlock instant automated EDA, natural language SQL queries, and AutoML benchmarks.
            </p>
            <div className="landing-cta-buttons">
              {isLoggedIn ? (
                <Link to="/dashboard" className="landing-btn-hero-primary">
                  <LayoutDashboard size={16} />
                  <span>Go to Workspace Dashboard</span>
                  <ArrowRight size={16} />
                </Link>
              ) : (
                <>
                  <button type="button" className="landing-btn-hero-primary" onClick={() => tryAsGuest(true)} disabled={guestBusy}>
                    <span>Try it free, no sign-up</span>
                    <ArrowRight size={16} />
                  </button>
                  <Link to="/login" className="landing-btn-hero-secondary">
                    <span>Sign in to keep your history</span>
                  </Link>
                </>
              )}
            </div>
          </div>
        </section>
      </main>

      {/* 7. SEMANTIC SEO FOOTER */}
      <footer className="landing-footer" role="contentinfo">
        <div className="landing-footer-container">
          <div className="landing-footer-brand-col">
            <div className="landing-brand">
              <img
                src="/CYPHERCORP Logo_dark_bg.png"
                alt="CypherCorp"
                className="landing-full-brand-logo-dark"
              />
            </div>
            <p className="landing-footer-desc">
              Enterprise-grade AI Data Intelligence &amp; AutoML Studio platform with Automated EDA,
              Natural Language SQL, and multi-model benchmarking.
            </p>
            <div className="landing-footer-badges">
              <span className="footer-pill">FastAPI</span>
              <span className="footer-pill">React 19</span>
              <span className="footer-pill">Scikit-Learn</span>
              <span className="footer-pill">Tenant Isolated</span>
            </div>
            <div className="landing-footer-socials">
              <a
                href="https://www.linkedin.com/in/saketraja/"
                target="_blank"
                rel="noopener noreferrer"
                className="landing-social-btn linkedin"
                aria-label="LinkedIn - Saket Raja"
              >
                <LinkedInIcon size={14} />
                <span>LinkedIn</span>
              </a>
              <a
                href="https://github.com/saketraja26"
                target="_blank"
                rel="noopener noreferrer"
                className="landing-social-btn github"
                aria-label="GitHub - saketraja26"
              >
                <GithubIcon size={14} />
                <span>GitHub</span>
              </a>
            </div>
          </div>

          <div className="landing-footer-nav-col">
            <h4>Capabilities</h4>
            <ul>
              <li><a href="#features">Automated EDA Engine</a></li>
              <li><a href="#showcase">Natural Language SQL</a></li>
              <li><a href="#showcase">AutoML Studio</a></li>
              <li><a href="#features">Tenant Isolation</a></li>
            </ul>
          </div>

          <div className="landing-footer-nav-col">
            <h4>Platform</h4>
            <ul>
              {isLoggedIn ? (
                <>
                  <li><Link to="/dashboard">Workspace Dashboard</Link></li>
                  <li><Link to="/datasets">Datasets Library</Link></li>
                  <li><Link to="/analysis">AI Analysis</Link></li>
                </>
              ) : (
                <>
                  <li><Link to="/login">Sign In</Link></li>
                  <li><Link to="/register">Create Account</Link></li>
                </>
              )}
              <li><a href="#faq">FAQ</a></li>
              <li><a href="/sitemap.xml">XML Sitemap</a></li>
            </ul>
          </div>

          <div className="landing-footer-nav-col">
            <h4>Connect</h4>
            <ul>
              <li>
                <a
                  href="https://www.linkedin.com/in/saketraja/"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="footer-link-with-icon"
                >
                  <LinkedInIcon size={14} />
                  <span>LinkedIn Profile</span>
                </a>
              </li>
              <li>
                <a
                  href="https://github.com/saketraja26"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="footer-link-with-icon"
                >
                  <GithubIcon size={14} />
                  <span>GitHub Profile</span>
                </a>
              </li>
              <li><span>Data Scientists</span></li>
              <li><span>ML Engineers</span></li>
            </ul>
          </div>
        </div>

        <div className="landing-footer-bottom">
          <p>© {new Date().getFullYear()} CypherCorp AI Studio. Created by Saket Raja. All rights reserved.</p>
          <div className="landing-footer-bottom-links">
            <a
              href="https://www.linkedin.com/in/saketraja/"
              target="_blank"
              rel="noopener noreferrer"
            >
              LinkedIn
            </a>
            <a
              href="https://github.com/saketraja26"
              target="_blank"
              rel="noopener noreferrer"
            >
              GitHub
            </a>
            <a href="/robots.txt">Robots.txt</a>
            <a href="/sitemap.xml">Sitemap.xml</a>
          </div>
        </div>
      </footer>
    </div>
  );
}

function GithubIcon({ size = 16, className = "" }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
    >
      <path d="M15 22v-4a4.8 4.8 0 0 0-1-3.5c3 0 6-2 6-5.5.08-1.25-.27-2.48-1-3.5.28-1.15.28-2.35 0-3.5 0 0-1 0-3 1.5-2.64-.5-5.36-.5-8 0C6 2 5 2 5 2c-.3 1.15-.3 2.35 0 3.5A5.403 5.403 0 0 0 4 9c0 3.5 3 5.5 6 5.5-.39.49-.68 1.05-.85 1.65-.17.6-.22 1.23-.15 1.85v4" />
      <path d="M9 18c-4.51 2-5-2-7-2" />
    </svg>
  );
}

function LinkedInIcon({ size = 16, className = "" }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
    >
      <path d="M16 8a6 6 0 0 1 6 6v7h-4v-7a2 2 0 0 0-2-2 2 2 0 0 0-2 2v7h-4v-7a6 6 0 0 1 6-6z" />
      <rect x="2" y="9" width="4" height="12" />
      <circle cx="4" cy="4" r="2" />
    </svg>
  );
}
