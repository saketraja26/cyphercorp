from urllib.parse import quote
import io
import re
import unicodedata
from typing import Tuple
import pandas as pd
from fastapi.responses import StreamingResponse


EXPORT_MIME_TYPES = {
    "csv": "text/csv",
    "excel": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "parquet": "application/octet-stream",
    "json": "application/json",
}

EXPORT_EXTENSIONS = {
    "csv": ".csv",
    "excel": ".xlsx",
    "xlsx": ".xlsx",
    "parquet": ".parquet",
    "json": ".json",
}


def sanitize_download_filename(name: str, export_format: str) -> str:
    """Format and sanitize safe filename for download attachment header."""
    # Keep letters and digits of any script, plus combining marks (Hindi vowel signs, accents), and - _ .
    clean_stem = "".join(
        ch if (ch.isalnum() or unicodedata.category(ch).startswith("M") or ch in "-_.") else "_"
        for ch in name.strip()
    )
    if not clean_stem:
        clean_stem = "dataset_export"

    ext = EXPORT_EXTENSIONS.get(export_format.lower(), f".{export_format.lower()}")
    if clean_stem.lower().endswith(ext):
        return clean_stem
    return f"{clean_stem}{ext}"


def export_dataframe_to_stream(
    df: pd.DataFrame,
    export_format: str = "csv",
    filename: str = "dataset_export",
) -> StreamingResponse:
    """
    Serialize DataFrame into in-memory bytes and stream directly back to client.
    Prevents large temporary file creation on server disk.
    """
    clean_format = export_format.lower().strip()
    if clean_format not in EXPORT_MIME_TYPES:
        raise ValueError(
            f"Unsupported export format '{export_format}'. Supported formats: {list(EXPORT_MIME_TYPES.keys())}"
        )

    buffer = io.BytesIO()
    media_type = EXPORT_MIME_TYPES[clean_format]
    out_filename = sanitize_download_filename(filename, clean_format)

    # Format specific serialization
    if clean_format == "csv":
        csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
        buffer.write(csv_bytes)
    elif clean_format in ["excel", "xlsx"]:
        # Ensure timezone-aware datetimes are rendered timezone-naive for openpyxl
        export_df = df.copy()
        for col in export_df.columns:
            if pd.api.types.is_datetime64_any_dtype(export_df[col]):
                try:
                    export_df[col] = export_df[col].dt.tz_localize(None)
                except Exception:
                    pass
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            export_df.to_excel(writer, index=False, sheet_name="Data")
    elif clean_format == "parquet":
        df.to_parquet(buffer, index=False, engine="pyarrow")
    elif clean_format == "json":
        json_bytes = df.to_json(orient="records", date_format="iso", indent=2).encode("utf-8")
        buffer.write(json_bytes)


    buffer.seek(0)

    # HTTP headers must be Latin-1, but dataset names can be in any script (Hindi, Japanese ...).
    # Send an ASCII fallback plus the RFC 5987 UTF-8 form so browsers still save the real name.
    ext = EXPORT_EXTENSIONS.get(clean_format, f".{clean_format}")
    ascii_name = out_filename.encode("ascii", "ignore").decode("ascii")
    ascii_stem = ascii_name[: -len(ext)] if ascii_name.lower().endswith(ext.lower()) else ascii_name
    if not re.search(r"[A-Za-z0-9]", ascii_stem):
        ascii_name = f"dataset_export{ext}"
    headers = {
        "Content-Disposition": f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(out_filename)}",
        "Access-Control-Expose-Headers": "Content-Disposition",
    }

    return StreamingResponse(
        buffer,
        media_type=media_type,
        headers=headers,
    )
