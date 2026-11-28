import io
import json
import re
from pathlib import Path
from typing import Any, BinaryIO, Tuple
import numpy as np
import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".json", ".xlsx", ".xls", ".parquet", ".pq"}


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Sanitize and deduplicate column names in a DataFrame."""
    new_cols = []
    seen_names: dict[str, int] = {}

    for i, col in enumerate(df.columns):
        col_str = str(col).strip()
        if not col_str or col_str.lower().startswith("unnamed:"):
            col_str = f"column_{i + 1}"
        
        # Replace newlines and excessive whitespace
        col_str = re.sub(r"[\r\n\t]+", " ", col_str).strip()

        # Handle duplicate column names
        if col_str in seen_names:
            seen_names[col_str] += 1
            col_str = f"{col_str}_{seen_names[col_str]}"
        else:
            seen_names[col_str] = 0

        new_cols.append(col_str)

    df.columns = new_cols
    return df


def parse_csv_stream(content: bytes) -> pd.DataFrame:
    """Parse CSV content with multiple encoding and delimiter fallbacks."""
    encodings = ["utf-8", "utf-8-sig", "latin1", "cp1252", "iso-8859-1"]
    
    for enc in encodings:
        try:
            # Try comma first
            return pd.read_csv(io.BytesIO(content), encoding=enc)
        except Exception:
            try:
                # Try auto-detect separator
                return pd.read_csv(io.BytesIO(content), encoding=enc, sep=None, engine="python")
            except Exception:
                continue
    
    raise ValueError("Could not parse CSV content. Please ensure the file uses standard UTF-8 or Latin-1 encoding.")


def parse_json_stream(content: bytes) -> pd.DataFrame:
    """Parse JSON content from bytes supporting record arrays or dictionary schemas."""
    # Try direct pd.read_json
    try:
        return pd.read_json(io.BytesIO(content))
    except Exception:
        pass

    # Try json.loads + json_normalize
    try:
        raw_text = content.decode("utf-8-sig", errors="replace")
        data = json.loads(raw_text)
        if isinstance(data, list):
            return pd.json_normalize(data)
        elif isinstance(data, dict):
            # If dictionary has a key containing a list of records
            for key, val in data.items():
                if isinstance(val, list) and len(val) > 0 and isinstance(val[0], dict):
                    return pd.json_normalize(val)
            return pd.DataFrame([data])
    except Exception as exc:
        raise ValueError(f"Could not parse JSON content: {str(exc)}")

    raise ValueError("Could not convert JSON content into tabular DataFrame format.")


def parse_excel_stream(content: bytes) -> pd.DataFrame:
    """Parse Excel (.xlsx / .xls) content from bytes using openpyxl."""
    try:
        return pd.read_excel(io.BytesIO(content), engine="openpyxl")
    except Exception as exc:
        try:
            # Fallback without explicit engine
            return pd.read_excel(io.BytesIO(content))
        except Exception as inner_exc:
            raise ValueError(f"Could not parse Excel spreadsheet: {str(inner_exc)}")


def parse_parquet_stream(content: bytes) -> pd.DataFrame:
    """Parse Parquet content from bytes using pyarrow."""
    try:
        return pd.read_parquet(io.BytesIO(content), engine="pyarrow")
    except Exception as exc:
        try:
            return pd.read_parquet(io.BytesIO(content))
        except Exception as inner_exc:
            raise ValueError(f"Could not parse Parquet file: {str(inner_exc)}")


PII_PATTERNS = {
    "EMAIL": re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", re.IGNORECASE),
    "PHONE": re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13})\b"),
}


def scan_pii_columns(df: pd.DataFrame, sample_size: int = 100) -> dict[str, list[str]]:
    """Scan sample values across DataFrame columns for Sensitive PII patterns."""
    pii_found = {}
    sample_df = df.head(sample_size)

    for col in sample_df.columns:
        col_str = str(col).lower()
        detected_types = set()

        # Check column name heuristics
        if "email" in col_str:
            detected_types.add("EMAIL")
        elif "ssn" in col_str or "social_security" in col_str:
            detected_types.add("SSN")
        elif "phone" in col_str or "mobile" in col_str:
            detected_types.add("PHONE")
        elif "card" in col_str or "credit" in col_str:
            detected_types.add("CREDIT_CARD")

        # Value regex inspection
        col_series = sample_df[col].dropna().astype(str)
        for pii_type, pattern in PII_PATTERNS.items():
            if any(pattern.search(val) for val in col_series):
                detected_types.add(pii_type)

        if detected_types:
            pii_found[str(col)] = sorted(list(detected_types))

    return pii_found


def ingest_file_stream(
    file_bytes: bytes,
    filename: str,
    content_type: str | None = None,
) -> Tuple[pd.DataFrame, dict[str, Any]]:
    """
    Standardize and ingest multi-format file streams (CSV, JSON, Excel, Parquet).
    Returns standardized DataFrame and comprehensive ingestion metadata with PII scan.
    """
    if not file_bytes:
        raise ValueError("The uploaded file stream is empty.")

    ext = Path(filename).suffix.lower()
    inferred_format = "csv"

    if ext in [".xlsx", ".xls"] or (content_type and "spreadsheet" in content_type):
        inferred_format = "excel"
        df = parse_excel_stream(file_bytes)
    elif ext in [".parquet", ".pq"] or (content_type and "parquet" in content_type):
        inferred_format = "parquet"
        df = parse_parquet_stream(file_bytes)
    elif ext == ".json" or (content_type and "json" in content_type):
        inferred_format = "json"
        df = parse_json_stream(file_bytes)
    elif ext == ".csv" or (content_type and "csv" in content_type) or not ext:
        inferred_format = "csv"
        df = parse_csv_stream(file_bytes)
    else:
        # Fallback inspection
        if file_bytes.startswith(b"PAR1"):
            inferred_format = "parquet"
            df = parse_parquet_stream(file_bytes)
        elif file_bytes.startswith(b"PK\x03\x04"):
            inferred_format = "excel"
            df = parse_excel_stream(file_bytes)
        else:
            inferred_format = "csv"
            df = parse_csv_stream(file_bytes)

    if df.empty:
        raise ValueError("The ingested file contains no tabular records.")

    # Clean and standardize columns
    df = clean_column_names(df)

    row_count, col_count = df.shape
    dtypes_map = {col: str(dtype) for col, dtype in df.dtypes.items()}
    null_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    pii_columns = scan_pii_columns(df)

    metadata = {
        "filename": filename,
        "format": inferred_format,
        "row_count": int(row_count),
        "column_count": int(col_count),
        "columns": list(df.columns),
        "dtypes": dtypes_map,
        "missing_counts": null_counts,
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "size_bytes": len(file_bytes),
        "pii_columns": pii_columns,
        "has_pii": len(pii_columns) > 0,
    }

    return df, metadata



def dataframe_to_preview(df: pd.DataFrame, max_rows: int = 50) -> list[dict[str, Any]]:
    """Convert dataframe slice to JSON-serializable list of row dictionaries."""
    sample_df = df.head(max_rows).copy()
    # Replace NaN/inf with None for valid JSON serialization
    sample_df = sample_df.replace({np.nan: None, np.inf: None, -np.inf: None})
    
    # Format datetime columns nicely
    for col in sample_df.columns:
        if pd.api.types.is_datetime64_any_dtype(sample_df[col]):
            sample_df[col] = sample_df[col].dt.strftime("%Y-%m-%d %H:%M:%S")
            
    return sample_df.to_dict(orient="records")
