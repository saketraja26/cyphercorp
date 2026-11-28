import logging
from typing import Any, Callable, Dict, Optional
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

logger = logging.getLogger("cyphercorp.scheduler")


class ConnectorSyncScheduler:
    """
    Periodic Incremental Sync Scheduler for Live Data Connectors.
    Schedules recurring connector background data pulls at configurable intervals.
    """

    def __init__(self):
        self.scheduler = BackgroundScheduler(daemon=True)
        self.scheduler.start()
        self._jobs: Dict[str, Any] = {}

    def schedule_connector_sync(
        self,
        connector_id: str,
        sync_func: Callable,
        interval_minutes: int = 60,
    ) -> str:
        """Schedule periodic data connector sync job."""
        job_id = f"sync_{connector_id}"

        # Remove existing job if present
        if job_id in self._jobs:
            self.cancel_sync(job_id)

        job = self.scheduler.add_job(
            func=sync_func,
            trigger=IntervalTrigger(minutes=interval_minutes),
            id=job_id,
            name=f"Periodic Connector Sync for {connector_id}",
            replace_existing=True,
        )
        self._jobs[job_id] = job
        logger.info(f"[SyncScheduler] Scheduled periodic sync '{job_id}' every {interval_minutes}m")
        return job_id

    def cancel_sync(self, job_id: str) -> bool:
        """Cancel a scheduled periodic sync job."""
        try:
            self.scheduler.remove_job(job_id)
            if job_id in self._jobs:
                del self._jobs[job_id]
            return True
        except Exception as exc:
            logger.warning(f"[SyncScheduler] Could not cancel job {job_id}: {exc}")
            return False

    def list_jobs(self) -> Dict[str, Any]:
        """List active scheduled background connector jobs."""
        return {
            j_id: {
                "id": j.id,
                "name": j.name,
                "next_run_time": str(j.next_run_time),
            }
            for j_id, j in self._jobs.items()
        }

    def shutdown(self):
        """Gracefully stop scheduler."""
        if self.scheduler.running:
            self.scheduler.shutdown(wait=False)


sync_scheduler = ConnectorSyncScheduler()
