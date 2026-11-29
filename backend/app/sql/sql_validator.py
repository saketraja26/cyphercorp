import re
from typing import Any
import sqlglot
import sqlglot.expressions as exp

DEFAULT_LIMIT = 1000

FORBIDDEN_AST_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.TruncateTable,
    exp.Command,
    exp.Transaction,
    exp.Pragma,
    exp.Grant,
    exp.Revoke,
    exp.Execute,
    exp.Merge,
)



# The only table a user query may read. Anything else (file-reading table functions such as
# read_csv('/any/path'), system tables, other schemas) would let a query escape the dataset.
ALLOWED_TABLE = "dataset"

# Belt and braces on top of the structural check below: functions that read files, list the
# filesystem, run nested SQL strings, or inspect the server.
BLOCKED_FUNCTION_NAMES = {
    "glob", "sniff_csv", "query", "query_table", "getenv", "current_setting", "load_extension",
    "parquet_scan", "csv_scan", "json_scan", "parquet_metadata", "parquet_schema",
    "parquet_file_metadata", "parquet_kv_metadata", "iceberg_scan", "delta_scan",
    "sqlite_scan", "postgres_scan", "mysql_scan", "pg_read_file", "pg_ls_dir",
}


def _function_name(node: exp.Expression) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.name or "").lower()
    return type(node).__name__.lower()


def _assert_safe_sources(ast: exp.Expression) -> None:
    """Reject anything that reads from somewhere other than the user's own dataset."""
    cte_names = {
        str(cte.alias).lower()
        for cte in ast.find_all(exp.CTE)
        if cte.alias
    }
    for table in ast.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            # FROM read_csv('/etc/passwd'), FROM glob('*'), FROM query('...') ...
            raise ValueError("Table functions and file access are not permitted. Query the 'dataset' table only.")
        if table.args.get("db") or table.args.get("catalog"):
            raise ValueError("Only the 'dataset' table can be queried.")
        name = str(table.name).lower()
        if name != ALLOWED_TABLE and name not in cte_names:
            raise ValueError(f"Unknown table '{table.name}'. Query the 'dataset' table only.")
    for func in ast.find_all(exp.Func):
        fname = _function_name(func)
        if fname in BLOCKED_FUNCTION_NAMES or fname.startswith("read_") or fname.startswith("duckdb_") or fname.startswith("pragma_"):
            raise ValueError(f"The function '{fname}' is not permitted.")


def clean_sql(raw_sql: str) -> str:
    """Remove markdown code blocks, comments, and trailing semicolons."""
    cleaned = re.sub(r"```(?:sql)?\s*", "", raw_sql, flags=re.IGNORECASE)
    cleaned = cleaned.replace("```", "").strip()

    # Remove single line comments -- ...
    cleaned = re.sub(r"--[^\n]*", "", cleaned)

    # Remove multi-line comments /* ... */
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL)

    cleaned = cleaned.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    return cleaned


def validate_sql(raw_sql: str, default_limit: int = DEFAULT_LIMIT) -> str:
    """
    Harden SQL sandbox via sqlglot AST parsing.
    Rejects any non-SELECT AST node, stacked queries, or DDL/DML commands.
    Enforces row limit directly on the AST node.
    """
    if not raw_sql or not raw_sql.strip():
        raise ValueError("SQL query cannot be empty.")

    cleaned = clean_sql(raw_sql)
    if not cleaned:
        raise ValueError("SQL query contains no executable statements.")

    # 1. Multi-statement check via sqlglot parser
    try:
        parsed_statements = [stmt for stmt in sqlglot.parse(cleaned, read="duckdb") if stmt is not None]
    except Exception as parse_err:
        try:
            parsed_statements = [stmt for stmt in sqlglot.parse(cleaned) if stmt is not None]
        except Exception:
            raise ValueError(f"SQL parsing error: {str(parse_err)}")

    if len(parsed_statements) != 1:
        raise ValueError("Multi-statement queries separated by semicolons are not permitted.")

    ast = parsed_statements[0]

    # 2. Must be a SELECT expression (or CTE WITH statement wrapping a SELECT)
    if not isinstance(ast, exp.Select):
        raise ValueError("Only read-only SELECT or WITH (CTE) queries are permitted.")

    # 3. Walk AST nodes and reject forbidden DDL/DML operations
    for node in ast.walk():
        if isinstance(node, FORBIDDEN_AST_NODES):
            forbidden_name = type(node).__name__.upper()
            raise ValueError(f"Unsafe SQL operation detected: {forbidden_name} statements are strictly forbidden.")

    # 3b. Only the user's own dataset may be read: no file access, no system tables
    _assert_safe_sources(ast)

    # 4. Enforce row limit on parsed AST node
    existing_limit = ast.args.get("limit")
    if existing_limit is None:
        ast = ast.limit(default_limit)
    else:
        try:
            val = int(existing_limit.expression.this)
            if val > default_limit:
                ast = ast.limit(default_limit)
        except Exception:
            pass

    return ast.sql(dialect="duckdb")

