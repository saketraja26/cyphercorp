"""Small in-memory rate limiting for the auth endpoints.

Per process: it resets on restart and is not shared between workers, which is enough to stop
casual password guessing, but put a gateway/WAF limit in front for anything stronger.
"""
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status

from app.config import settings


def client_ip(request: Request) -> str:
    """Best-effort real client IP.

    X-Forwarded-For is client-controllable at its LEFT end (a caller can send their own value and the
    proxy appends to it), so the left-most entry cannot be trusted. The proxies we run behind append
    the address they actually saw, so we count from the RIGHT: `trusted_proxy_hops` is how many
    trusted proxies sit in front of this app (default 1).
    """
    hops = max(0, int(settings.trusted_proxy_hops))
    forwarded = request.headers.get("x-forwarded-for", "")
    parts = [p.strip() for p in forwarded.split(",") if p.strip()]
    if hops and parts:
        return parts[-hops] if len(parts) >= hops else parts[0]
    return request.client.host if request.client else "unknown"


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_seconds: float):
        self.limit = limit
        self.window = window_seconds
        self._hits: dict[str, deque] = defaultdict(deque)

    def _prune(self, key: str, now: float) -> deque:
        hits = self._hits[key]
        while hits and now - hits[0] > self.window:
            hits.popleft()
        if not hits:
            self._hits.pop(key, None)
            return deque()
        return hits

    def blocked(self, key: str) -> bool:
        return len(self._prune(key, time.monotonic())) >= self.limit

    def record(self, key: str) -> None:
        now = time.monotonic()
        self._prune(key, now)
        self._hits[key].append(now)

    def reset(self, key: str) -> None:
        self._hits.pop(key, None)

    def clear(self) -> None:
        self._hits.clear()


def too_many(detail: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=detail, headers={"Retry-After": "600"})


# Failed sign-ins only: a victim cannot be locked out by an attacker who just keeps making wrong guesses
# from elsewhere, because the per-account counter is keyed on the account AND the caller's address.
FAILED_LOGIN_PER_IP = SlidingWindowLimiter(limit=15, window_seconds=600)
FAILED_LOGIN_PER_ACCOUNT_AND_IP = SlidingWindowLimiter(limit=6, window_seconds=600)
# Every attempt counts for these.
REGISTER_PER_IP = SlidingWindowLimiter(limit=15, window_seconds=3600)
GOOGLE_PER_IP = SlidingWindowLimiter(limit=30, window_seconds=600)


def check_login_allowed(ip: str, account: str) -> None:
    if FAILED_LOGIN_PER_IP.blocked(ip) or FAILED_LOGIN_PER_ACCOUNT_AND_IP.blocked(f"{account}|{ip}"):
        raise too_many("Too many failed sign-in attempts. Please wait a few minutes and try again.")


def record_login_failure(ip: str, account: str) -> None:
    FAILED_LOGIN_PER_IP.record(ip)
    FAILED_LOGIN_PER_ACCOUNT_AND_IP.record(f"{account}|{ip}")


def record_login_success(ip: str, account: str) -> None:
    FAILED_LOGIN_PER_ACCOUNT_AND_IP.reset(f"{account}|{ip}")


def check_counted(limiter: SlidingWindowLimiter, ip: str, detail: str) -> None:
    if limiter.blocked(ip):
        raise too_many(detail)
    limiter.record(ip)
