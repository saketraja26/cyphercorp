from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
from sqlalchemy import create_engine, inspect, text
from app.connectors.base import BaseConnector


class RelationalConnector(BaseConnector):
    """
    Live Read-Only Database Connector for PostgreSQL, MySQL, and SQLite.
    Supports incremental loading via cursor (timestamp or primary key ID).
    """

    def __init__(self, connection_config: Dict[str, Any]):
        super().__init__(connection_config)
        self.db_url = connection_config.get("db_url", "")
        self.engine = create_engine(self.db_url, echo=False) if self.db_url else None

    def test_connection(self) -> bool:
        if not self.engine:
            return False
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def fetch_schema(self) -> List[Dict[str, Any]]:
        if not self.engine:
            return []
        try:
            insp = inspect(self.engine)
            tables = []
            for t_name in insp.get_table_names()[:20]:
                cols = insp.get_columns(t_name)
                tables.append({
                    "table_name": t_name,
                    "columns": [{"name": c["name"], "type": str(c["type"])} for c in cols],
                })
            return tables
        except Exception as exc:
            raise ValueError(f"Failed to fetch database schema: {str(exc)}")

    def fetch_data(
        self,
        table_name: str,
        incremental_cursor: Optional[Any] = None,
        limit: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, Any]:
        if not self.engine:
            raise ValueError("No valid database connection configured.")

        limit_clause = f" LIMIT {int(limit)}" if limit else ""
        where_clause = ""
        if incremental_cursor:
            cursor_col = self.config.get("cursor_column", "id")
            where_clause = f" WHERE {cursor_col} > '{incremental_cursor}'"

        query = f"SELECT * FROM {table_name}{where_clause}{limit_clause}"
        df = pd.read_sql(query, self.engine)

        next_cursor = None
        if not df.empty and self.config.get("cursor_column") in df.columns:
            next_cursor = str(df[self.config["cursor_column"]].iloc[-1])

        return df, next_cursor

    def close(self):
        """Dispose SQLAlchemy connection engine pool."""
        if self.engine:
            self.engine.dispose()

