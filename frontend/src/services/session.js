/**
 * Who is using the app, and where that is remembered.
 *
 * - A GUEST (no account) lives in sessionStorage: it belongs to this browser tab and is gone when the tab
 *   or browser is closed. The server also deletes a guest's files after a period of inactivity.
 * - A SIGNED-IN user lives in localStorage: remembered on this device, so history is kept.
 *
 * Everything that needs the token or the user goes through here, never straight to storage.
 */

const memory = {}; // fallback if the browser blocks storage (private modes, strict settings)

function read(store, key) {
  try {
    return store.getItem(key);
  } catch {
    return memory[`${store === sessionStorage ? "s" : "l"}:${key}`] ?? null;
  }
}

function write(store, key, value) {
  try {
    store.setItem(key, value);
  } catch {
    memory[`${store === sessionStorage ? "s" : "l"}:${key}`] = value;
  }
}

function remove(store, key) {
  try {
    store.removeItem(key);
  } catch {
    delete memory[`${store === sessionStorage ? "s" : "l"}:${key}`];
  }
}

const KEYS = ["access_token", "user_info"];

/** The current login token: this tab's guest session first, then a remembered sign-in. */
export const getAccessToken = () => read(sessionStorage, "access_token") || read(localStorage, "access_token");

export const getStoredUser = () => {
  try {
    return JSON.parse(read(sessionStorage, "user_info") || read(localStorage, "user_info") || "null");
  } catch {
    return null;
  }
};

export const isGuestSession = () => !!getAccessToken() && !!getStoredUser()?.is_guest;

/** Forget the current login everywhere (this tab and this device). */
export function clearAuth() {
  KEYS.forEach((k) => {
    remove(sessionStorage, k);
    remove(localStorage, k);
  });
}

/** Remember a login. Guests are kept for this tab only; signed-in users are remembered on this device. */
export function saveSession(token, user, { guest = false } = {}) {
  if (guest) {
    // Only this tab's session: never touch a remembered sign-in belonging to someone else.
    KEYS.forEach((k) => remove(sessionStorage, k));
  } else {
    clearAuth();
  }
  const store = guest ? sessionStorage : localStorage;
  write(store, "access_token", token);
  if (user) write(store, "user_info", JSON.stringify(user));
}

/** Update the cached user details in whichever place the current login lives. */
export function updateStoredUser(user) {
  if (!user) return;
  const store = read(sessionStorage, "access_token") ? sessionStorage : localStorage;
  write(store, "user_info", JSON.stringify(user));
}
