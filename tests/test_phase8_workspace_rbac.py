import os
import sys
import unittest

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.models.workspace import WorkspaceRole, Workspace, Membership


class TestPhase8WorkspaceRbac(unittest.TestCase):
    def test_workspace_roles_enum(self):
        self.assertEqual(WorkspaceRole.ADMIN, "admin")
        self.assertEqual(WorkspaceRole.ANALYST, "analyst")
        self.assertEqual(WorkspaceRole.VIEWER, "viewer")

    def test_workspace_instantiation(self):
        ws = Workspace(id=1, name="Acme Analytics", owner_user_id=42)
        mem = Membership(id=10, user_id=42, workspace_id=1, role=WorkspaceRole.ADMIN)

        self.assertEqual(ws.name, "Acme Analytics")
        self.assertEqual(mem.role, "admin")


if __name__ == "__main__":
    unittest.main()
