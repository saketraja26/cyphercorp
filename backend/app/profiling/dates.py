"""One place that turns a column of text into dates, correctly.

pandas' default guesses the day/month order from the FIRST value only. For a dd/mm/yyyy column that
starts with an ambiguous date like 05/06/2024 it picks month-first, reads that one wrongly (May 6
instead of June 5) and turns every later date with a day above 12 into a blank, which then silently
vanishes from forecasts and trends, or (in the cleaner) is written back into the user's file.

Here the order is decided from the whole column: a first number above 12 can only be a day, a second
number above 12 can only be a day too. A column with neither (every date is 12th or earlier) is truly
ambiguous and is read month-first, as pandas always did.
"""
import re
import warnings

import pandas as pd

_NUMERIC_DATE = re.compile(r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2}|\d{4})(?:[ T].*)?$")


def detect_day_first(values) -> bool | None:
    """True = day first, False = month first, None = not a numeric d/m/y column or not decidable."""
    first_gt12 = second_gt12 = False
    matched = total = 0
    for v in values:
        total += 1
        m = _NUMERIC_DATE.match(str(v))
        if not m:
            continue
        matched += 1
        first_gt12 |= int(m.group(1)) > 12
        second_gt12 |= int(m.group(2)) > 12
    if total == 0 or matched < 0.9 * total:
        return None
    if first_gt12 and not second_gt12:
        return True
    if second_gt12 and not first_gt12:
        return False
    return False  # all ambiguous (or contradictory): month-first, the long-standing default


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse a column to datetimes (unreadable values become NaT)."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pd.to_datetime(series, errors="coerce")

    text = series.astype("string").str.strip()
    non_null = text.dropna()
    day_first = detect_day_first(non_null.unique()) if len(non_null) else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pandas warns when it has to guess a format
        if day_first is None:
            return pd.to_datetime(series, errors="coerce")  # ISO dates, "Jan 5 2024", times...
        return pd.to_datetime(text, errors="coerce", dayfirst=day_first, format="mixed")


def looks_like_dates(series: pd.Series, min_share: float = 0.9, sample_size: int = 50) -> bool:
    """True if (almost) every non-blank value in a text column reads as a date."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    sample = series.dropna().head(sample_size)
    if len(sample) == 0:
        return False
    return bool(parse_dates(sample).notna().mean() >= min_share)
