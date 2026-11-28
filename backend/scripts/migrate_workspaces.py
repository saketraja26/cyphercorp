import asyncio
import os
import sys
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.config import settings
from app.models.user import User
from app.models.workspace import Workspace, Membership, Organization


async def migrate_workspaces():
    """Migrate single-user data to multi-tenant personal workspaces."""
    db_url = settings.database_url
    engine = create_async_engine(db_url, echo=False)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as db:
        res = await db.execute(select(User))
        users = res.scalars().all()
        created_cnt = 0

        for user in users:
            # Check if default workspace exists
            ws_res = await db.execute(select(Workspace).where(Workspace.owner_user_id == user.id))
            ws = ws_res.scalar_one_or_none()
            if not ws:
                ws = Workspace(
                    name=f"{user.email.split('@')[0]}'s Workspace",
                    owner_user_id=user.id,
                )
                db.add(ws)
                await db.commit()
                await db.refresh(ws)

                # Add membership as Admin
                mem = Membership(
                    user_id=user.id,
                    workspace_id=ws.id,
                    role="admin",
                )
                db.add(mem)
                await db.commit()
                created_cnt += 1

        print(f"[Workspace Migration] Successfully created {created_cnt} default personal workspaces.")


if __name__ == "__main__":
    asyncio.run(migrate_workspaces())
