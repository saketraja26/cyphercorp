from fastapi import APIRouter, Depends, HTTPException, status
from app.auth.dependencies import get_current_user
from app.jobs.queue import JobStatus, job_manager
from app.models.user import User

router = APIRouter(
    prefix="/jobs",
    tags=["Jobs"],
)


@router.get("/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str, current_user: User = Depends(get_current_user)):
    """Retrieve job execution status, progress, and result (sign-in required).

    Jobs do not record an owner yet; job ids are random UUIDs. Add an owner when jobs start being created.
    """
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    return job
