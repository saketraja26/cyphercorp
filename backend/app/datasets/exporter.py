import io
import re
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
    clean_stem = re.sub(r"[^\w\-_.]", "_", name.strip())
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

    headers = {
        "Content-Disposition": f'attachment; filename="{out_filename}"',
        "Access-Control-Expose-Headers": "Content-Disposition",
    }

    return StreamingResponse(
        buffer,
        media_type=media_type,
        headers=headers,
    )
