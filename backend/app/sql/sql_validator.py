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

