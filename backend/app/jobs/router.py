from fastapi import APIRouter, HTTPException, status
from app.jobs.queue import JobStatus, job_manager

router = APIRouter(
    prefix="/jobs",
    tags=["Jobs"],
)


@router.get("/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str):
    """Retrieve job execution status, progress, and result."""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    return job
