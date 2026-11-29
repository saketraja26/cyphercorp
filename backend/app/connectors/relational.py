from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from app.connectors.base import BaseConnector
from app.connectors.safety import CONNECT_TIMEOUT_SECONDS


class RelationalConnector(BaseConnector):
    """
    Live Read-Only Database Connector for PostgreSQL, MySQL, and SQLite.
    Supports incremental loading via cursor (timestamp or primary key ID).
    """

    def __init__(self, connection_config: Dict[str, Any]):
        super().__init__(connection_config)
        self.db_url = connection_config.get("db_url", "")
        self.engine = None
        if self.db_url:
            backend = make_url(self.db_url).get_backend_name()
            # Remote databases get a connect timeout so a dead host cannot hang a request.
            connect_args = {"connect_timeout": CONNECT_TIMEOUT_SECONDS} if backend in ("postgresql", "mysql") else {}
            self.engine = create_engine(self.db_url, echo=False, connect_args=connect_args)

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

        # Never splice a user-supplied name into SQL: it must be a real table of this database, and is quoted.
        insp = inspect(self.engine)
        if table_name not in insp.get_table_names():
            raise ValueError(f"Table '{table_name}' was not found in this database.")
        quote = self.engine.dialect.identifier_preparer.quote
        quoted_table = quote(table_name)

        limit_clause = f" LIMIT {int(limit)}" if limit else ""
        where_clause = ""
        params: Dict[str, Any] = {}
        if incremental_cursor:
            cursor_col = self.config.get("cursor_column", "id")
            if cursor_col not in {c["name"] for c in insp.get_columns(table_name)}:
                raise ValueError(f"Column '{cursor_col}' was not found in table '{table_name}'.")
            where_clause = f" WHERE {quote(cursor_col)} > :cursor"
            params["cursor"] = str(incremental_cursor)

        query = text(f"SELECT * FROM {quoted_table}{where_clause}{limit_clause}")
        df = pd.read_sql(query, self.engine, params=params)

        next_cursor = None
        if not df.empty and self.config.get("cursor_column") in df.columns:
            next_cursor = str(df[self.config["cursor_column"]].iloc[-1])

        return df, next_cursor

    def close(self):
        """Dispose SQLAlchemy connection engine pool."""
        if self.engine:
            self.engine.dispose()

