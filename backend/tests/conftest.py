"""Point backend tests at a throwaway SQLite DB and upload dir before anything imports the app.

Without this, tests that import `app.*` bind the engine to whatever DATABASE_URL the
developer's .env holds (e.g. a real local Postgres), and tests that create/delete users
would run against it.
"""
import os
import tempfile

TEST_TMP = tempfile.mkdtemp(prefix="cc_tests_")
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{TEST_TMP}/test.db".replace("\\", "/")
os.environ["UPLOAD_DIR"] = os.path.join(TEST_TMP, "uploads")
