import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { useEffect, useState } from "react";

import Sidebar from "./components/Sidebar";
import Header from "./components/Header";
import GuestBanner from "./components/GuestBanner";

import Dashboard from "./pages/Dashboard";
import Datasets from "./pages/Datasets";
import DataStudio from "./pages/DataStudio";
import Forecast from "./pages/Forecast";
import Analysis from "./pages/Analysis";
import SqlAnalyst from "./pages/SqlAnalyst";
import MlStudio from "./pages/MlStudio";
import Settings from "./pages/Settings";
import Login from "./pages/Login";
import Landing from "./pages/Landing";
import AdminLogin from "./pages/AdminLogin";
import AdminDashboard from "./pages/AdminDashboard";

import { getAccessToken, startGuestSession, warmUpBackend } from "./services/api";
import ErrorBoundary from "./components/ErrorBoundary";

function ProtectedLayout() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  // Nobody has to sign in: a visitor with no session gets a private guest workspace automatically.
  // Signing in is optional, for keeping files and history.
  const [status, setStatus] = useState(() => (getAccessToken() ? "ready" : "starting"));

  useEffect(() => {
    if (status !== "starting") return;
    let cancelled = false;
    startGuestSession()
      .then(() => !cancelled && setStatus("ready"))
      .catch(() => !cancelled && setStatus("failed")); // e.g. guest mode switched off: fall back to the login page
    return () => {
      cancelled = true;
    };
  }, [status]);

  if (status === "failed") {
    return <Navigate to="/login" replace />;
  }
  if (status === "starting") {
    return (
      <div className="app-loading" role="status">
        Setting up your private workspace...
      </div>
    );
  }

  return (
    <div className="app">
      <Sidebar isOpen={mobileMenuOpen} onClose={() => setMobileMenuOpen(false)} />

      <div className="main">
        <Header
          isMobileMenuOpen={mobileMenuOpen}
          onToggleMobileMenu={() => setMobileMenuOpen((prev) => !prev)}
        />

        <GuestBanner />

        <ErrorBoundary>
          <Routes>
            <Route path="/dashboard" element={<Dashboard />} />
            <Route path="/datasets" element={<Datasets />} />
            <Route path="/studio" element={<DataStudio />} />
            <Route path="/studio/:datasetId" element={<DataStudio />} />
            <Route path="/forecast" element={<Forecast />} />
            <Route path="/forecast/:datasetId" element={<Forecast />} />
            <Route path="/analysis" element={<Analysis />} />
            <Route path="/analysis/:datasetId" element={<Analysis />} />
            <Route path="/sql" element={<SqlAnalyst />} />
            <Route path="/sql/:datasetId" element={<SqlAnalyst />} />
            <Route path="/ml" element={<MlStudio />} />
            <Route path="/ml/:datasetId" element={<MlStudio />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="*" element={<Navigate to="/dashboard" replace />} />
          </Routes>
        </ErrorBoundary>
      </div>
    </div>
  );
}



function App() {
  useEffect(() => {
    warmUpBackend();
  }, []);

  return (
    <BrowserRouter>
      <Routes>
        {/* Public Homepage & Showcase (Always visible on root /) */}
        <Route path="/" element={<Landing />} />
        <Route path="/landing" element={<Landing />} />
        <Route path="/features" element={<Landing />} />
        <Route path="/faq" element={<Landing />} />

        {/* Authentication */}
        <Route path="/login" element={<Login />} />
        <Route path="/register" element={<Login />} />

        {/* Admin Panel (separate auth, no sidebar) */}
        <Route path="/admin" element={<AdminLogin />} />
        <Route path="/admin/dashboard" element={<AdminDashboard />} />

        {/* Protected Application Workspace */}
        <Route path="/*" element={<ProtectedLayout />} />
      </Routes>
    </BrowserRouter>
  );
}

export default App;