import os
import math
import time
from pathlib import Path
from typing import Any, List, Optional
import numpy as np
import pandas as pd
import duckdb


def get_duckdb_conn() -> duckdb.DuckDBPyConnection:
    """Return an in-memory DuckDB connection."""
    return duckdb.connect(database=":memory:")


def _format_duckdb_source(file_path: str) -> str:
    """
    Format DuckDB source function based on file extension.
    Escapes single quotes in path.
    """
    path_str = str(Path(file_path).resolve()).replace("\\", "/")
    escaped_path = path_str.replace("'", "''")
    if path_str.lower().endswith(".parquet") or path_str.lower().endswith(".pq"):
        return f"read_parquet('{escaped_path}')"
    else:
        return f"read_csv_auto('{escaped_path}', header=True)"


def _sanitize_val(val: Any) -> Any:
    """Ensure values are JSON-serializable."""
    if val is None or pd.isna(val):
        return None
    if isinstance(val, (int, bool, str)):
        return val
    if isinstance(val, float):
        return None if (math.isnan(val) or math.isinf(val)) else round(val, 4)
    if isinstance(val, (np.integer, np.floating)):
        return _sanitize_val(val.item())
    return str(val)


def get_dataset_schema_duckdb(file_path: str) -> dict[str, Any]:
    """
    Inspect dataset schema, row count, column data types, and sample rows using DuckDB.
    Avoids loading full file into Pandas memory.
    """
    conn = get_duckdb_conn()
    try:
        source_expr = _format_duckdb_source(file_path)
        
        # Get total row count
        count_res = conn.execute(f"SELECT COUNT(*) FROM {source_expr}").fetchone()
        total_rows = count_res[0] if count_res else 0
        
        # Describe schema
        schema_df = conn.execute(f"DESCRIBE SELECT * FROM {source_expr}").df()
        
        # Get sample 5 rows for column value inspection
        sample_df = conn.execute(f"SELECT * FROM {source_expr} LIMIT 5").df()
        
        columns = []
        for _, row in schema_df.iterrows():
            col_name = str(row["column_name"])
            col_type = str(row["column_type"]).upper()
            
            # Map DuckDB types to simplified SQL types
            if any(t in col_type for t in ("INT", "HUGEINT", "TINYINT", "SMALLINT", "BIGINT")):
                sql_type = "INTEGER"
            elif any(t in col_type for t in ("FLOAT", "DOUBLE", "DECIMAL", "REAL")):
                sql_type = "REAL"
            elif any(t in col_type for t in ("DATE", "TIME", "TIMESTAMP")):
                sql_type = "DATETIME"
            elif "BOOL" in col_type:
                sql_type = "BOOLEAN"
            else:
                sql_type = "TEXT"
                
            sample_vals = []
            if col_name in sample_df.columns:
                unique_s = sample_df[col_name].dropna().unique()[:5]
                sample_vals = [_sanitize_val(v) for v in unique_s]

            columns.append({
                "name": col_name,
                "data_type": sql_type,
                "duckdb_type": col_type,
                "sample_values": sample_vals,
            })

        # Top 3 sample rows
        sample_rows_df = sample_df.head(3)
        sample_rows = [
            {k: _sanitize_val(v) for k, v in r.items()}
            for r in sample_rows_df.to_dict(orient="records")
        ]

        return {
            "table_name": "dataset",
            "total_rows": int(total_rows),
            "column_count": len(columns),
            "columns": columns,
            "sample_rows": sample_rows,
        }
    finally:
        conn.close()


def execute_sql_duckdb(file_path: str, sql_query: str) -> dict[str, Any]:
    """
    Execute SQL query directly against dataset using DuckDB.
    Replaces table reference 'dataset' with DuckDB read_parquet / read_csv_auto source.
    """
    conn = get_duckdb_conn()
    try:
        source_expr = _format_duckdb_source(file_path)
        
        # Load the data into memory under the name 'dataset', THEN switch off all file access and lock
        # the settings, so nothing in the user's query can read other files on the server.
        conn.execute(f"CREATE TABLE dataset AS SELECT * FROM {source_expr}")
        conn.execute("SET enable_external_access=false")
        conn.execute("SET lock_configuration=true")
        
        # Get total dataset rows
        total_rows_res = conn.execute("SELECT COUNT(*) FROM dataset").fetchone()
        total_dataset_rows = total_rows_res[0] if total_rows_res else 0
        
        start_time = time.perf_counter()
        rel = conn.execute(sql_query)
        result_df = rel.df()
        execution_time_ms = round((time.perf_counter() - start_time) * 1000, 2)
        
        upper_sql = sql_query.upper()
        is_aggregate = any(
            agg in upper_sql for agg in ("COUNT(", "SUM(", "AVG(", "MIN(", "MAX(", "GROUP BY")
        )
        
        columns = list(result_df.columns)
        formatted_rows = [
            {k: _sanitize_val(v) for k, v in row.items()}
            for row in result_df.to_dict(orient="records")
        ]

        return {
            "sql": sql_query,
            "columns": columns,
            "rows": formatted_rows,
            "row_count": len(formatted_rows),
            "total_dataset_rows": int(total_dataset_rows),
            "scanned_percentage": 100.0,
            "is_aggregate": is_aggregate,
            "execution_time_ms": execution_time_ms,
        }
    except Exception as exc:
        raise ValueError(f"DuckDB SQL execution error: {str(exc)}") from exc
    finally:
        conn.close()


def profile_dataset_duckdb(file_path: str) -> dict[str, Any]:
    """
    Perform high-performance dataset profiling using batched DuckDB aggregations.
    Executes in a single pass to profile datasets with 100k+ rows in < 0.1s.
    """
    conn = get_duckdb_conn()
    try:
        source_expr = _format_duckdb_source(file_path)
        conn.execute(f"CREATE VIEW dataset AS SELECT * FROM {source_expr}")

        # Row count & schema
        row_count_res = conn.execute("SELECT COUNT(*) FROM dataset").fetchone()
        row_count = int(row_count_res[0]) if row_count_res else 0

        schema_df = conn.execute("DESCRIBE SELECT * FROM dataset").df()
        column_count = len(schema_df)

        if column_count == 0 or row_count == 0:
            return {
                "row_count": row_count,
                "column_count": column_count,
                "memory_usage_kb": 0.0,
                "columns": [],
                "missing_values": {},
                "numeric_statistics": {},
            }

        # Build batched aggregate expressions
        select_exprs = []
        col_meta = []

        for _, row in schema_df.iterrows():
            col_name = str(row["column_name"])
            col_type = str(row["column_type"]).upper()
            escaped_col = f'"{col_name}"'
            is_numeric = any(t in col_type for t in ("INT", "FLOAT", "DOUBLE", "DECIMAL", "REAL", "HUGEINT", "TINYINT", "SMALLINT", "BIGINT"))

            col_meta.append((col_name, col_type, is_numeric))

            select_exprs.append(f"COUNT(*) - COUNT({escaped_col}) AS \"{col_name}__nulls\"")
            select_exprs.append(f"COUNT(DISTINCT {escaped_col}) AS \"{col_name}__uniq\"")

            if is_numeric:
                select_exprs.append(f"MIN({escaped_col}) AS \"{col_name}__min\"")
                select_exprs.append(f"MAX({escaped_col}) AS \"{col_name}__max\"")
                select_exprs.append(f"AVG({escaped_col}) AS \"{col_name}__avg\"")
                select_exprs.append(f"MEDIAN({escaped_col}) AS \"{col_name}__med\"")

        batch_sql = f"SELECT {', '.join(select_exprs)} FROM dataset"
        batch_df = conn.execute(batch_sql).df()
        batch_row = batch_df.iloc[0]

        columns_profile = []
        missing_values = {}
        numeric_statistics = {}

        for col_name, col_type, is_numeric in col_meta:
            missing_count = int(batch_row[f"{col_name}__nulls"])
            unique_count = int(batch_row[f"{col_name}__uniq"])
            missing_pct = round(missing_count / row_count * 100, 2) if row_count > 0 else 0.0

            columns_profile.append({
                "name": col_name,
                "data_type": col_type,
                "missing_values": missing_count,
                "missing_percentage": missing_pct,
                "unique_values": unique_count,
            })

            if missing_count > 0:
                missing_values[col_name] = missing_count

            if is_numeric and f"{col_name}__min" in batch_row:
                min_val = batch_row[f"{col_name}__min"]
                if min_val is not None and not pd.isna(min_val):
                    numeric_statistics[col_name] = {
                        "min": _sanitize_val(min_val),
                        "max": _sanitize_val(batch_row[f"{col_name}__max"]),
                        "mean": _sanitize_val(batch_row[f"{col_name}__avg"]),
                        "median": _sanitize_val(batch_row[f"{col_name}__med"]),
                    }

        file_size_kb = 0.0
        p = Path(file_path)
        if p.exists():
            file_size_kb = round(p.stat().st_size / 1024, 2)

        return {
            "row_count": row_count,
            "column_count": column_count,
            "memory_usage_kb": file_size_kb,
            "columns": columns_profile,
            "missing_values": missing_values,
            "numeric_statistics": numeric_statistics,
        }
    finally:
        conn.close()



def load_dataset_dataframe(
    file_path: str,
    columns: Optional[List[str]] = None,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load dataset into Pandas DataFrame via DuckDB with column projection & limit pushdown.
    """
    conn = get_duckdb_conn()
    try:
        source_expr = _format_duckdb_source(file_path)
        cols_str = "*"
        if columns:
            escaped_cols = [f'"{c}"' for c in columns]
            cols_str = ", ".join(escaped_cols)
            
        limit_str = f" LIMIT {int(limit)}" if limit is not None else ""
        query = f"SELECT {cols_str} FROM {source_expr}{limit_str}"
        return conn.execute(query).df()
    finally:
        conn.close()
