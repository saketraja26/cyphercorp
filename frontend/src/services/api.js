import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "http://127.0.0.1:8000",
  timeout: 180000, // 180 seconds to comfortably accommodate free-tier cloud cold starts & data processing
});

api.interceptors.request.use(
  (config) => {
    const token = localStorage.getItem("access_token");
    if (token) {
      config.headers = config.headers || {};
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (error) => Promise.reject(error)
);

// Everything cached in this browser on behalf of the signed-in user. Cleared whenever the user changes
// (logout, expiry, a different sign-in) so the next person on a shared computer cannot see it.
export function clearUserCaches() {
  try {
    localStorage.removeItem("cached_datasets");
    localStorage.removeItem("cached_datasets_timestamp");
    Object.keys(localStorage)
      .filter((k) => k.startsWith("ml_benchmark_"))
      .forEach((k) => localStorage.removeItem(k));
  } catch {
    // storage unavailable: nothing cached to clear
  }
}

const isGuestStored = () => {
  try {
    return !!JSON.parse(localStorage.getItem("user_info") || "null")?.is_guest;
  } catch {
    return false;
  }
};

// Several requests usually fail together when a session ends. Only the first should clear the session and
// choose where to go, otherwise a later one (which no longer sees the guest flag) overrides the redirect.
let sessionEnding = false;

api.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.status === 401 && sessionEnding) {
      return Promise.reject(error);
    }
    if (error.response?.status === 401) {
      const wasGuest = isGuestStored();
      localStorage.removeItem("access_token");
      localStorage.removeItem("user_info");
      clearUserCaches();
      const p = window.location.pathname;
      if (p !== "/login" && p !== "/register" && p !== "/" && !p.startsWith("/admin")) {
        // A guest whose 24 hours ended gets an explanation on the homepage, not an unexplained login form.
        sessionEnding = true; // the page is about to reload; ignore the other requests that fail with it
        window.location.href = wasGuest ? "/?session=expired" : "/login";
      }
    }
    return Promise.reject(error);
  }
);

// -------------------------
// WARM-UP & SYSTEM HELPERS
// -------------------------

let warmUpInitiated = false;

export const warmUpBackend = async () => {
  if (warmUpInitiated) return;
  warmUpInitiated = true;
  try {
    // Non-blocking ping to initiate cloud container wake-up early
    await api.get("/health", { timeout: 60000 });
  } catch {
    // Silently ignore ping errors
  }
};

// -------------------------
// AUTH SERVICES
// -------------------------

export const loginUser = async ({ email, password }) => {
  const cleanIdentifier = (email || "").trim();
  clearUserCaches();

  try {
    const response = await api.post("/auth/login", { email: cleanIdentifier, password });
    const data = response.data;
    if (data.is_admin || data.admin_token) {
      localStorage.setItem("admin_token", data.admin_token || data.access_token);
      localStorage.setItem("user_role", "admin");
      localStorage.removeItem("access_token");
      localStorage.removeItem("user_info");
    } else if (data.access_token) {
      localStorage.setItem("access_token", data.access_token);
      localStorage.removeItem("admin_token");
      localStorage.removeItem("user_role");
      if (data.user) {
        localStorage.setItem("user_info", JSON.stringify(data.user));
      }
    }
    return data;
  } catch (err) {
    // If backend rejected string with 422 (e.g. email validation) or not found, try adminLogin endpoint
    if (err.response?.status === 422 || err.response?.status === 401 || !cleanIdentifier.includes("@")) {
      try {
        const adminRes = await adminLogin({ username: cleanIdentifier, password });
        if (adminRes?.admin_token) {
          localStorage.setItem("admin_token", adminRes.admin_token);
          localStorage.setItem("user_role", "admin");
          localStorage.removeItem("access_token");
          localStorage.removeItem("user_info");
          return {
            is_admin: true,
            admin_token: adminRes.admin_token,
            access_token: adminRes.admin_token,
          };
        }
      } catch (adminErr) {
        // If admin login also failed, re-throw the original error
        throw err;
      }
    }
    throw err;
  }
};

export const getStoredUser = () => {
  try {
    return JSON.parse(localStorage.getItem("user_info") || "null");
  } catch {
    return null;
  }
};

export const isGuestSession = () =>
  !!localStorage.getItem("access_token") && !!getStoredUser()?.is_guest;

// Public guest-mode limits (session length, upload caps) for the website's trust copy.
export const getGuestPolicy = async () => {
  const response = await api.get("/auth/guest/policy");
  return response.data;
};

// Open an anonymous workspace: no account, data is private and auto-deleted.
export const startGuestSession = async () => {
  const response = await api.post("/auth/guest");
  localStorage.setItem("access_token", response.data.access_token);
  localStorage.removeItem("admin_token");
  localStorage.removeItem("user_role");
  clearUserCaches();
  if (response.data.user) {
    localStorage.setItem("user_info", JSON.stringify(response.data.user));
  }
  return response.data;
};

// Turn the current guest session into a saved account (all data is kept).
export const upgradeGuest = async ({ name, email, password }) => {
  const response = await api.post("/auth/guest/upgrade", { name, email, password });
  localStorage.setItem("access_token", response.data.access_token);
  if (response.data.user) {
    localStorage.setItem("user_info", JSON.stringify(response.data.user));
  }
  return response.data;
};

export const registerUser = async ({ name, email, password }) => {
  clearUserCaches();
  const response = await api.post("/auth/register", { name, email, password });
  if (response.data.access_token) {
    localStorage.setItem("access_token", response.data.access_token);
    if (response.data.user) {
      localStorage.setItem("user_info", JSON.stringify(response.data.user));
    }
  }
  return response.data;
};

export const loginWithGoogle = async (credential) => {
  clearUserCaches();
  const response = await api.post("/auth/google", { credential });
  if (response.data.access_token) {
    localStorage.setItem("access_token", response.data.access_token);
    if (response.data.user) {
      localStorage.setItem("user_info", JSON.stringify(response.data.user));
    }
  }
  return response.data;
};

export const getCurrentUser = async () => {
  const response = await api.get("/auth/me");
  if (response.data) {
    localStorage.setItem("user_info", JSON.stringify(response.data));
  }
  return response.data;
};

export const updateProfile = async ({ name }) => {
  const response = await api.put("/auth/profile", { name });
  if (response.data) {
    localStorage.setItem("user_info", JSON.stringify(response.data));
  }
  return response.data;
};

export const changePassword = async ({ current_password, new_password }) => {
  const response = await api.put("/auth/change-password", {
    current_password,
    new_password,
  });
  return response.data;
};

export const logoutUser = () => {
  localStorage.removeItem("access_token");
  localStorage.removeItem("user_info");
  clearUserCaches();
  window.location.href = "/";
};

// -------------------------
// DATASET SERVICES
// -------------------------

let inFlightDatasetsPromise = null;

const DATASET_CACHE_KEY = "cached_datasets";
const DATASET_CACHE_TIME_KEY = "cached_datasets_timestamp";
const DATASET_CACHE_TTL_MS = 30 * 1000; // 30 seconds TTL

export const getCachedDatasets = () => {
  try {
    const rawTime = localStorage.getItem(DATASET_CACHE_TIME_KEY);
    if (rawTime) {
      const timestamp = parseInt(rawTime, 10);
      if (Date.now() - timestamp > DATASET_CACHE_TTL_MS) {
        return []; // Expired cache
      }
    }
    const raw = localStorage.getItem(DATASET_CACHE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
};

export const setCachedDatasets = (datasets) => {
  try {
    if (Array.isArray(datasets)) {
      localStorage.setItem(DATASET_CACHE_KEY, JSON.stringify(datasets));
      localStorage.setItem(DATASET_CACHE_TIME_KEY, String(Date.now()));
    }
  } catch (e) {
    console.warn("Could not cache datasets to localStorage", e);
  }
};


export const getDatasets = (forceRefresh = false) => {
  // Deduplicate concurrent in-flight requests
  if (inFlightDatasetsPromise && !forceRefresh) {
    return inFlightDatasetsPromise;
  }

  inFlightDatasetsPromise = api.get("/datasets/")
    .then((response) => {
      if (response?.data && Array.isArray(response.data)) {
        setCachedDatasets(response.data);
      }
      return response;
    })
    .finally(() => {
      inFlightDatasetsPromise = null;
    });

  return inFlightDatasetsPromise;
};

// Auto-generated plain-language findings for the latest (or given) dataset.
export const getInsightsFeed = async (datasetId) => {
  const response = await api.get("/datasets/insights-feed", {
    params: datasetId ? { dataset_id: datasetId } : undefined,
  });
  return response.data;
};

// Dashboard "next best step" for the latest (or given) dataset.
export const getNextStep = async (datasetId) => {
  const response = await api.get("/datasets/next-step", {
    params: datasetId ? { dataset_id: datasetId } : undefined,
  });
  return response.data;
};

// Built-in sample datasets (sales, churn, HR).
export const getSamples = async () => {
  const response = await api.get("/datasets/samples");
  return response.data;
};

export const loadSample = async (key) => {
  const response = await api.post(`/datasets/samples/${key}`);
  // The dataset list changed; drop the short-lived cache so lists refresh.
  localStorage.removeItem("cached_datasets");
  localStorage.removeItem("cached_datasets_timestamp");
  return response.data;
};

export const uploadDataset = async (file) => {
  const formData = new FormData();
  formData.append("file", file);
  const response = await api.post("/datasets/upload", formData, {
    headers: {
      "Content-Type": "multipart/form-data",
    },
  });
  // Invalidate in-flight and update fresh
  getDatasets(true).catch(() => { });
  return response.data;
};

export const getDatasetAnalysis = async (datasetId, regenerate = false) => {
  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  const response = await api.get(`/datasets/${datasetId}/analysis`, {
    params: regenerate ? { regenerate: true } : undefined,
  });
  return response.data;
};

export const regenerateDatasetAiAnalysis = async (datasetId) => {
  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  const response = await api.post(`/datasets/${datasetId}/regenerate-ai-analysis`);
  return response.data;
};

// -------------------------
// DATA STUDIO & PIPELINE SERVICES
// -------------------------

export const cleanDataset = async (datasetId, { mode = "automated", config = {}, preview_only = false }) => {
  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  const response = await api.post(`/datasets/${datasetId}/clean`, {
    mode,
    config,
    preview_only,
  });
  return response.data;
};

export const getDatasetCleaningProfile = async (datasetId) => {
  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  const response = await api.get(`/datasets/${datasetId}/cleaning-profile`);
  return response.data;
};

export const restoreOriginalDataset = async (datasetId) => {
  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  const response = await api.post(`/datasets/${datasetId}/restore-original`);
  return response.data;
};

export const getForecastCandidates = async (datasetId) => {
  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  const response = await api.get(`/datasets/${datasetId}/forecast/candidates`);
  return response.data;
};

export const runForecast = async (
  datasetId,
  {
    target_column,
    date_column,
    forecast_horizon = 30,
    frequency = "auto",
    model_type = "auto",
    confidence_interval = 0.95,
    aggregation = "mean",
    resample = null,
  }
) => {
  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  const response = await api.post(`/datasets/${datasetId}/forecast`, {
    target_column,
    date_column,
    forecast_horizon,
    frequency,
    model_type,
    confidence_interval,
    aggregation,
    resample,
  });
  return response.data;
};

export const runScenarioForecast = async (
  datasetId,
  { query, chat_history = [], target_column = null, date_column = null, forecast_horizon = null, model_type = "auto" }
) => {
  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  try {
    const response = await api.post(`/datasets/${datasetId}/scenario-forecast`, {
      query,
      chat_history,
      target_column,
      date_column,
      forecast_horizon,
      model_type,
    });
    return response.data;
  } catch (err) {
    if (err.response?.status === 404) {
      const fallbackResponse = await api.post(`/api/v1/scenario-forecast`, {
        dataset_id: datasetId,
        query,
        chat_history,
        target_column,
        date_column,
        forecast_horizon,
        model_type,
      });
      return fallbackResponse.data;
    }
    throw err;
  }
};


export const exportDataset = async (datasetId, format = "csv") => {

  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  const response = await api.get(`/datasets/${datasetId}/export`, {
    params: { format },
    responseType: "blob",
  });
  return response;
};


// -------------------------
// SQL ANALYST SERVICES
// -------------------------

export const getDatasetSqlSchema = async (datasetId) => {
  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  const response = await api.get(`/datasets/${datasetId}/sql/schema`);
  return response.data;
};

export const executeSqlQuery = async (datasetId, { query, sql, mode = "nl" }) => {
  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  const response = await api.post(`/datasets/${datasetId}/sql/query`, {
    query,
    sql,
    mode,
  });
  return response.data;
};

// -------------------------
// AUTOML SERVICES
// -------------------------

export const getDatasetMlTargets = async (datasetId) => {
  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  const response = await api.get(`/datasets/${datasetId}/ml/targets`);
  return response.data;
};

export const trainAutoMl = async (
  datasetId,
  { target_column, excluded_features, included_features, selected_algorithm }
) => {
  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  const response = await api.post(
    `/datasets/${datasetId}/ml/train`,
    {
      target_column,
      excluded_features,
      included_features,
      selected_algorithm,
    },
    {
      timeout: 300000, // 5 minutes dedicated timeout for ML model benchmarking on cloud
    }
  );
  return response.data;
};

export const getDatasetBenchmark = async (datasetId) => {
  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  const response = await api.get(`/datasets/${datasetId}/ml/benchmark`);
  return response.data;
};

export const predictAutoMl = async (
  datasetId,
  { model_file, features, selected_model_name }
) => {
  if (!datasetId) {
    throw new Error("Dataset ID is missing");
  }
  const response = await api.post(
    `/datasets/${datasetId}/ml/predict`,
    {
      model_file,
      features,
      selected_model_name,
    },
    {
      timeout: 60000,
    }
  );
  return response.data;
};

// -------------------------
// ASYNC JOB SERVICES
// -------------------------

export const getJobStatus = async (jobId) => {
  if (!jobId) {
    throw new Error("Job ID is missing");
  }
  const response = await api.get(`/jobs/${jobId}`);
  return response.data;
};

export const pollJobStatus = async (jobId, onProgress = null, intervalMs = 1500, maxAttempts = 200) => {
  let attempts = 0;
  while (attempts < maxAttempts) {
    const job = await getJobStatus(jobId);
    if (onProgress && typeof onProgress === "function") {
      onProgress(job);
    }
    if (job.status === "done") {
      return job.result;
    }
    if (job.status === "failed") {
      throw new Error(job.error || job.message || "Background job failed.");
    }
    attempts += 1;
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
  throw new Error("Job status polling timed out.");
};


// -------------------------
// ADMIN SERVICES
// -------------------------

const adminApi = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "http://127.0.0.1:8000",
  timeout: 15000,
});

adminApi.interceptors.request.use((config) => {
  const adminToken = localStorage.getItem("admin_token");
  if (adminToken) {
    config.headers = config.headers || {};
    config.headers.Authorization = `Bearer ${adminToken}`;
  }
  return config;
});

export const adminLogin = async ({ username, password }) => {
  const response = await adminApi.post("/admin/login", { username, password });
  if (response.data.admin_token) {
    localStorage.setItem("admin_token", response.data.admin_token);
  }
  return response.data;
};

export const adminLogout = () => {
  localStorage.removeItem("admin_token");
};

export const getAdminSettings = async () => {
  const response = await adminApi.get("/admin/settings");
  return response.data;
};

export const updateAdminSettings = async ({ active_provider, active_model }) => {
  const response = await adminApi.put("/admin/settings", {
    active_provider,
    active_model,
  });
  return response.data;
};

export const getAdminProviders = async () => {
  const response = await adminApi.get("/admin/providers");
  return response.data;
};

export default api;