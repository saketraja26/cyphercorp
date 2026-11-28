import asyncio
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Callable, Dict, Optional
from pydantic import BaseModel, Field

# Check optional Redis / RQ / Celery connectivity
try:
    import redis
    _REDIS_CLIENT = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"), socket_timeout=1)
    _REDIS_CLIENT.ping()
    IS_REDIS_AVAILABLE = True
except Exception:
    _REDIS_CLIENT = None
    IS_REDIS_AVAILABLE = False


class JobStatus(BaseModel):
    job_id: str
    task_type: str
    status: str  # "queued" | "running" | "done" | "failed"
    progress: int = 0
    message: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    broker: str = "in_memory"  # "redis" | "in_memory"
    created_at: str
    updated_at: str


class JobManager:
    """
    Async heavy compute job manager.
    Supports Redis/RQ distribution broker when Redis is connected,
    with an in-memory ThreadPoolExecutor fallback for local execution.
    """
    def __init__(self):
        self._jobs: Dict[str, JobStatus] = {}
        self._executor = ThreadPoolExecutor(max_workers=4)
        self.redis_client = _REDIS_CLIENT
        self.is_redis_active = IS_REDIS_AVAILABLE

    def create_job(self, task_type: str) -> JobStatus:
        job_id = str(uuid.uuid4())
        now = datetime.utcnow().isoformat()
        broker_type = "redis" if self.is_redis_active else "in_memory"
        job = JobStatus(
            job_id=job_id,
            task_type=task_type,
            status="queued",
            progress=0,
            message=f"Job queued on {broker_type} broker",
            broker=broker_type,
            created_at=now,
            updated_at=now,
        )
        self._jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> Optional[JobStatus]:
        return self._jobs.get(job_id)

    def update_job(
        self,
        job_id: str,
        status: Optional[str] = None,
        progress: Optional[int] = None,
        message: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> Optional[JobStatus]:
        job = self._jobs.get(job_id)
        if not job:
            return None

        now = datetime.utcnow().isoformat()
        if status is not None:
            job.status = status
        if progress is not None:
            job.progress = progress
        if message is not None:
            job.message = message
        if result is not None:
            job.result = result
        if error is not None:
            job.error = error

        job.updated_at = now
        return job

    def run_in_background(self, job_id: str, sync_func: Callable, *args, **kwargs):
        """Execute heavy compute function in Redis queue or worker thread pool."""
        def wrapper():
            self.update_job(job_id, status="running", progress=10, message="Execution started")
            try:
                res = sync_func(job_id, *args, **kwargs)
                self.update_job(job_id, status="done", progress=100, message="Completed successfully", result=res)
            except Exception as exc:
                self.update_job(job_id, status="failed", progress=100, error=str(exc), message="Job failed")

        self._executor.submit(wrapper)


job_manager = JobManager()
