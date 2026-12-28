"""
Central Dataset Loader for AI-MADAC.
Provides universal dataset ingestion, automatic delimiter and encoding detection,
structural validation, data type inference, and normalization for CSV and Excel files.
"""

import csv
import io
import logging
import re
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pandas as pd
from fastapi import HTTPException, status

logger = logging.getLogger(__name__)

# Supported delimiters to evaluate
CANDIDATE_DELIMITERS = [",", ";", "\t", "|"]

# Encodings to try in priority order
CANDIDATE_ENCODINGS = ["utf-8-sig", "utf-8", "cp1252", "iso-8859-1"]


def detect_csv_encoding_and_delimiter(
    content: bytes,
) -> Tuple[str, str, dict[str, Any]]:
    """
    Automatically detect the text encoding and the most structurally consistent delimiter.
    
    Evaluates candidate delimiters based on:
    - Number of columns produced in the header
    - Consistency of field count across sample data rows
    - Header vs row field count match
    - Parser validation
    """
    decoded_text: str | None = None
    detected_encoding: str | None = None

    for enc in CANDIDATE_ENCODINGS:
        try:
            decoded_full = content.decode(enc)
            decoded_text = decoded_full[:100000]
            detected_encoding = enc
            break
        except UnicodeDecodeError:
            continue

    if decoded_text is None or detected_encoding is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The CSV could not be decoded with a supported text encoding (UTF-8, CP1252, ISO-8859-1).",
        )

    # Take representative non-empty sample lines (up to 50 lines)
    sample_lines = [line.strip() for line in decoded_text.splitlines() if line.strip()][:50]
    if not sample_lines:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded CSV file is empty.",
        )

    best_delimiter = ","
    best_score = -1.0
    delimiter_evaluations: dict[str, Any] = {}

    for sep in CANDIDATE_DELIMITERS:
        try:
            parsed_rows = [row for row in csv.reader(sample_lines, delimiter=sep) if row]
            if not parsed_rows:
                continue

            header_fields = len(parsed_rows[0])
            data_rows = parsed_rows[1:]
            
            if header_fields < 2:
                # Delimiter did not split header into multiple fields
                score = 0.0
                consistency = 0.0
            else:
                row_lengths = [len(r) for r in data_rows]
                if row_lengths:
                    exact_matches = sum(1 for length in row_lengths if length == header_fields)
                    consistency = exact_matches / len(row_lengths)
                else:
                    consistency = 1.0

                # Score combines column count and row consistency
                score = (header_fields * 100.0) * (consistency ** 2)

            delimiter_evaluations[sep] = {
                "header_fields": header_fields,
                "consistency": consistency,
                "score": score,
            }

            if score > best_score:
                best_score = score
                best_delimiter = sep

        except Exception as e:
            logger.debug(f"Failed delimiter evaluation for '{sep}': {e}")
            continue

    # Structural Validation:
    # If the winning delimiter produced only 1 column, but the header contains candidate delimiter chars,
    # investigate whether an alternative candidate delimiter was overlooked.
    first_line = sample_lines[0]
    if best_score <= 0.0:
        found_candidates = [sep for sep in CANDIDATE_DELIMITERS if sep in first_line]
        if found_candidates:
            for sep in found_candidates:
                try:
                    test_df = pd.read_csv(
                        io.BytesIO(content[:100000]),
                        sep=sep,
                        encoding=detected_encoding,
                        nrows=10,
                        engine="python",
                    )
                    if len(test_df.columns) > 1:
                        best_delimiter = sep
                        best_score = len(test_df.columns) * 100.0
                        break
                except Exception:
                    continue

        if best_score <= 0.0 and len(found_candidates) > 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unable to reliably determine the CSV delimiter. Please verify that the file is a valid CSV.",
            )

    logger.info(
        f"Detected CSV encoding '{detected_encoding}', delimiter '{best_delimiter}' "
        f"(score: {best_score}, evals: {delimiter_evaluations})"
    )

    return detected_encoding, best_delimiter, delimiter_evaluations


def _infer_dayfirst(str_series: pd.Series) -> bool:
    """Infer whether numeric ambiguous dates (e.g. 01/25/2024 vs 25/01/2024) are day-first."""
    pattern = re.compile(r"^(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{2,4})(?:\s|$|T)")
    saw_first_gt_12 = False
    saw_second_gt_12 = False
    for val in str_series.head(500):
        m = pattern.match(str(val).strip())
        if not m:
            continue
        p1, p2 = int(m.group(1)), int(m.group(2))
        if p1 > 12:
            saw_first_gt_12 = True
        if p2 > 12:
            saw_second_gt_12 = True
        if saw_first_gt_12 and saw_second_gt_12:
            break
    if saw_second_gt_12 and not saw_first_gt_12:
        return False
    return True


def _looks_like_date_string(str_series: pd.Series) -> bool:
    """Check if sample strings match realistic date or timestamp shapes (avoiding IDs/phones)."""
    date_patterns = (
        r"^\d{4}[-/\.]\d{1,2}[-/\.]\d{1,2}(?:[T\s]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$",
        r"^\d{1,2}[-/\.]\d{1,2}[-/\.]\d{2,4}(?:[T\s]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$",
        r"^\d{1,2}[-\s][A-Za-z]{3,9}[-\s,]\s*\d{2,4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$",
        r"^[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$",
    )
    combined = "|".join(f"(?:{p})" for p in date_patterns)
    sample = str_series.head(200)
    return bool(sample.str.match(combined).mean() >= 0.8)


def infer_and_convert_column_types(df: pd.DataFrame, detected_delimiter: str = ",") -> Tuple[pd.DataFrame, list[str]]:
    """
    Infer and convert column data types on the current DataFrame.
    Supports integer, float (including US thousands and European comma-decimals),
    datetime (ISO-8601, US, EU, named-month), boolean, and string.
    """
    converted_columns: list[str] = []

    for col in df.columns:
        # Only process object / string columns for type inference
        if not pd.api.types.is_object_dtype(df[col]) and not pd.api.types.is_string_dtype(df[col]):
            continue

        non_null_series = df[col].dropna()
        if non_null_series.empty:
            continue

        str_series = non_null_series.astype(str).str.strip()

        # 1. US thousands-grouped numeric detection (e.g. "1,234", "$12,345.67")
        # Check BEFORE European decimal so "1,234" is never misparsed as 1.234!
        currency_stripped = (
            str_series.str.replace(r"[$€£¥]", "", regex=True)
            .str.replace(r"\s+", "", regex=True)
        )
        us_thousands_pattern = r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$"
        euro_non_thousands_pattern = r"^-?\d+,(?:\d{1,2}|\d{4,})$"
        euro_decimal_pattern = r"^-?\d+,\d+$"

        has_us_thousands = currency_stripped.str.match(us_thousands_pattern).mean() >= 0.8
        has_euro_non_thousands = currency_stripped.str.match(euro_non_thousands_pattern).mean() >= 0.2

        if has_us_thousands and not has_euro_non_thousands:
            full_cleaned = (
                df[col].astype("string").str.strip()
                .str.replace(r"[$€£¥]", "", regex=True)
                .str.replace(r"\s+", "", regex=True)
                .str.replace(",", "", regex=False)
            )
            numeric_converted = pd.to_numeric(full_cleaned, errors="coerce")
            if numeric_converted.loc[non_null_series.index].notna().mean() >= 0.95:
                valid_nums = numeric_converted.dropna()
                if not valid_nums.empty and (valid_nums % 1 == 0).all() and numeric_converted.isna().sum() == 0:
                    df[col] = numeric_converted.astype("int64")
                else:
                    df[col] = numeric_converted
                converted_columns.append(col)
                continue

        # 2. European decimal detection (e.g. "2,55", "100,00", "-123,45")
        euro_matches = currency_stripped.str.match(euro_decimal_pattern).mean()
        if euro_matches >= 0.8 and (has_euro_non_thousands or (detected_delimiter in (";", "\t") and not has_us_thousands)):
            full_cleaned = (
                df[col].astype("string").str.strip()
                .str.replace(r"[$€£¥]", "", regex=True)
                .str.replace(r"\s+", "", regex=True)
                .str.replace(",", ".", regex=False)
            )
            converted = pd.to_numeric(full_cleaned, errors="coerce")
            if converted.loc[non_null_series.index].notna().mean() >= 0.95:
                df[col] = converted
                converted_columns.append(col)
                continue

        # 3. Datetime detection (ISO-8601, US/EU numeric dates, named months)
        # Checked before skipping alphabetic strings so "2024-01-15T10:30:00Z" and "01-Dec-2023"
        # are detected regardless of column name.
        if _looks_like_date_string(str_series):
            dayfirst = _infer_dayfirst(str_series)
            try:
                sample_dates = pd.to_datetime(str_series.head(100), errors="coerce", format="mixed", dayfirst=dayfirst)
                valid_sample = sample_dates.dropna()
                if len(valid_sample) > 0 and sample_dates.notna().mean() >= 0.85:
                    years_ok = valid_sample.dt.year.between(1900, 2100).all()
                    if years_ok:
                        parsed_full = pd.to_datetime(df[col], errors="coerce", format="mixed", dayfirst=dayfirst)
                        if parsed_full.loc[non_null_series.index].notna().mean() >= 0.95:
                            df[col] = parsed_full
                            converted_columns.append(col)
                            continue
            except Exception:
                pass

        # If values contain letters (e.g. cancellation 'C' in InvoiceNo, alphanumeric IDs, or "Yes"/"No"),
        # do not coerce to numeric measures.
        has_letters = str_series.str.contains(r"[a-zA-Z]").any()
        if has_letters:
            continue

        # 4. Standard numeric detection (integers or floats with dot decimal)
        numeric_sample = pd.to_numeric(currency_stripped, errors="coerce")
        if numeric_sample.notna().mean() >= 0.95:
            full_cleaned = (
                df[col].astype("string").str.strip()
                .str.replace(r"[$€£¥]", "", regex=True)
                .str.replace(r"\s+", "", regex=True)
            )
            numeric_converted = pd.to_numeric(full_cleaned, errors="coerce")
            # Avoid silently discarding valid non-empty strings that failed conversion
            if numeric_converted.loc[non_null_series.index].notna().all():
                valid_nums = numeric_converted.dropna()
                if not valid_nums.empty and (valid_nums % 1 == 0).all() and numeric_converted.isna().sum() == 0:
                    df[col] = numeric_converted.astype("int64")
                else:
                    df[col] = numeric_converted
                converted_columns.append(col)
                continue

    return df, converted_columns


def detect_column_quality_warnings(df: pd.DataFrame) -> list[str]:
    """Identify columns that remain text/string due to a minority of invalid/mixed values."""
    warnings: list[str] = []
    for col in df.columns:
        if not pd.api.types.is_object_dtype(df[col]) and not pd.api.types.is_string_dtype(df[col]):
            continue
        non_null = df[col].dropna()
        if len(non_null) < 5:
            continue
        str_series = non_null.astype(str).str.strip()
        cleaned = (
            str_series.str.replace(r"[$€£¥]", "", regex=True)
            .str.replace(r"\s+", "", regex=True)
            .str.replace(",", "", regex=False)
        )
        numeric_parsed = pd.to_numeric(cleaned, errors="coerce")
        valid_ratio = float(numeric_parsed.notna().mean())
        if 0.7 <= valid_ratio < 1.0:
            bad_examples = str_series[numeric_parsed.isna()].unique()[:3].tolist()
            bad_count = int(numeric_parsed.isna().sum())
            warnings.append(
                f"Column '{col}' appears mostly numeric ({valid_ratio * 100:.1f}%) but has "
                f"{bad_count} non-numeric value(s) preserved as text (examples: {bad_examples})."
            )
    return warnings


def _pivot_vertical_records_if_needed(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """
    Detect vertical key-value record sheets (exactly 2 columns where field names
    repeat vertically for each record, e.g. Order ID / Order Date / Customer / City...)
    and pivot them into a standard wide tabular DataFrame BEFORE deduplication.
    """
    if df.shape[1] != 2 or len(df) < 12:
        return df, False

    col0, col1 = str(df.columns[0]).strip(), str(df.columns[1]).strip()
    keys_series = df.iloc[:, 0].astype("string").str.strip()
    valid_keys = keys_series.dropna()
    if valid_keys.empty:
        return df, False

    n_unique = int(valid_keys.nunique())
    if not (3 <= n_unique <= 40):
        return df, False

    # Require high repetition across keys (each field repeats >= 3 times on average)
    if len(valid_keys) / n_unique < 3.0:
        return df, False

    # Normalize key matcher to recognize header anchor like 'Order_ID' == 'Order ID'
    norm = lambda s: re.sub(r"[\s_]+", " ", str(s).strip()).lower()
    col0_norm = norm(col0)
    unique_norms = {norm(k) for k in valid_keys.unique()}

    anchor_norm = None
    header_is_first_field = False
    if col0_norm in unique_norms:
        anchor_norm = col0_norm
        header_is_first_field = True
    else:
        first_norm = norm(valid_keys.iloc[0])
        # If first key repeats roughly as often as the most common key, treat as record boundary
        key_counts = valid_keys.map(norm).value_counts()
        if first_norm in key_counts and key_counts[first_norm] >= 3:
            anchor_norm = first_norm

    if not anchor_norm:
        return df, False

    records: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    if header_is_first_field and col1:
        current[col0] = col1

    for _, row in df.iterrows():
        raw_k = row.iloc[0]
        if pd.isna(raw_k):
            continue
        k = re.sub(r"\s+", " ", str(raw_k).strip())
        v = row.iloc[1]
        if norm(k) == anchor_norm:
            if current:
                records.append(current)
            anchor_key = col0 if header_is_first_field else k
            current = {anchor_key: v}
        else:
            current[k] = v
    if current:
        records.append(current)

    if len(records) < 3:
        return df, False

    wide_df = pd.DataFrame(records)
    logger.info(
        "Auto-pivoted vertical key-value sheet (%d rows x 2 cols) into %d records x %d cols: %s",
        len(df), len(wide_df), len(wide_df.columns), list(wide_df.columns),
    )
    return wide_df, True


def load_dataset(
    content: bytes | None = None,
    file_path: str | Path | None = None,
    filename: str | None = None,
) -> Tuple[pd.DataFrame, dict[str, Any]]:
    """
    Central dataset loading function.
    
    Accepts raw bytes or a file path, detects delimiters/encoding, validates structure,
    and returns a clean, typed Pandas DataFrame along with ingestion metadata.
    """
    if content is None and file_path is not None:
        p = Path(file_path)
        filename = filename or p.name
        with open(p, "rb") as f:
            content = f.read()

    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The file content is empty.",
        )

    filename = filename or "dataset"
    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    malformed_rows_skipped = 0
    malformed_line_samples: list[dict[str, Any]] = []
    warnings: list[str] = []

    def _read_csv_tracking_bad_lines(sep: str, encoding: str) -> tuple[pd.DataFrame, int, list[dict[str, Any]]]:
        """Read CSV strictly first; if malformed lines exist, count and log them explicitly."""
        try:
            parsed_df = pd.read_csv(
                io.BytesIO(content),
                sep=sep,
                encoding=encoding,
                on_bad_lines="error",
            )
            return parsed_df, 0, []
        except pd.errors.ParserError as pe:
            logger.warning(f"Malformed CSV rows detected with delimiter '{sep}': {pe}. Recovering with tracking...")
            skipped_count = 0
            samples: list[dict[str, Any]] = []

            def _bad_line_handler(bad_line: list[str]) -> None:
                nonlocal skipped_count
                skipped_count += 1
                if len(samples) < 5:
                    samples.append({
                        "field_count": len(bad_line),
                        "preview": [str(x)[:40] for x in bad_line[:6]],
                    })
                return None

            parsed_df = pd.read_csv(
                io.BytesIO(content),
                sep=sep,
                encoding=encoding,
                engine="python",
                on_bad_lines=_bad_line_handler,
            )
            return parsed_df, skipped_count, samples

    if extension in (".xlsx", ".xls"):
        try:
            df = pd.read_excel(io.BytesIO(content))
        except Exception as e:
            logger.error(f"Failed to parse Excel file: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unable to parse Excel file: {e}",
            )
        detected_encoding = None
        detected_delimiter = None
        evaluations = {}
    elif extension == ".csv" or not extension:
        detected_encoding, detected_delimiter, evaluations = detect_csv_encoding_and_delimiter(content)
        
        # Read the CSV with detected parameters while tracking malformed lines
        try:
            df, malformed_rows_skipped, malformed_line_samples = _read_csv_tracking_bad_lines(
                sep=detected_delimiter,
                encoding=detected_encoding,
            )
        except Exception as e:
            logger.warning(f"CSV parse failed with {e}; retrying with python engine...")
            try:
                skipped_fallback = 0
                samples_fallback: list[dict[str, Any]] = []

                def _bad_line_fallback(bad_line: list[str]) -> None:
                    nonlocal skipped_fallback
                    skipped_fallback += 1
                    if len(samples_fallback) < 5:
                        samples_fallback.append({
                            "field_count": len(bad_line),
                            "preview": [str(x)[:40] for x in bad_line[:6]],
                        })
                    return None

                df = pd.read_csv(
                    io.BytesIO(content),
                    sep=detected_delimiter,
                    encoding=detected_encoding,
                    engine="python",
                    on_bad_lines=_bad_line_fallback,
                )
                malformed_rows_skipped = skipped_fallback
                malformed_line_samples = samples_fallback
            except Exception as e2:
                logger.error(f"Failed to parse CSV file: {e2}")
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unable to process CSV file with detected delimiter '{detected_delimiter}': {e2}",
                )

        # Structural Validation:
        # If the file produces 1 column, but the header contains candidate delimiter characters,
        # it is an invalid parse. Retry using candidate delimiters.
        if len(df.columns) == 1:
            col_name = str(df.columns[0])
            for sep in CANDIDATE_DELIMITERS:
                if sep in col_name and sep != detected_delimiter:
                    logger.info(f"Retrying single-column parse with delimiter '{sep}'...")
                    try:
                        retry_df, retry_skipped, retry_samples = _read_csv_tracking_bad_lines(
                            sep=sep,
                            encoding=detected_encoding,
                        )
                        if len(retry_df.columns) > 1:
                            df = retry_df
                            detected_delimiter = sep
                            malformed_rows_skipped = retry_skipped
                            malformed_line_samples = retry_samples
                            break
                    except Exception:
                        continue

            if len(df.columns) == 1 and any(s in col_name for s in CANDIDATE_DELIMITERS):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Detected 1 column from a file whose header appears to contain multiple fields. Unable to parse table structure.",
                )

        if malformed_rows_skipped > 0:
            warnings.append(
                f"{malformed_rows_skipped} malformed CSV row(s) with inconsistent column counts could not be parsed and were skipped."
            )
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{extension}'. Allowed: .csv, .xlsx, .xls",
        )

    if df.empty or len(df.columns) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The file contains no readable tabular data.",
        )

    # Universal normalization: clean column whitespace and missing values
    df.columns = [re.sub(r"\s+", " ", str(col).strip()) for col in df.columns]

    for col in df.select_dtypes(include=["object", "string"]).columns:
        cleaned = df[col].astype("string").str.strip()
        df[col] = cleaned.replace({
            "": pd.NA,
            "N/A": pd.NA,
            "NA": pd.NA,
            "null": pd.NA,
            "None": pd.NA,
            "NULL": pd.NA,
            "nan": pd.NA,
        })

    # Drop completely blank rows (track true original count including malformed rows)
    original_rows = len(df) + malformed_rows_skipped
    non_malformed_rows = len(df)
    df = df.dropna(how="all")
    blank_rows_dropped = non_malformed_rows - len(df)

    # Auto-pivot vertical key-value record sheets (e.g. Order ID / Customer / City...) BEFORE dedup
    df, was_pivoted = _pivot_vertical_records_if_needed(df)
    if was_pivoted:
        df.columns = [re.sub(r"\s+", " ", str(col).strip()) for col in df.columns]

    # Infer and convert column data types
    df, converted_cols = infer_and_convert_column_types(df, detected_delimiter=detected_delimiter or ",")
    warnings.extend(detect_column_quality_warnings(df))

    duplicate_rows_detected = int(df.duplicated().sum()) if not df.empty else 0

    metadata = {
        "file_type": extension.lstrip("."),
        "detected_encoding": detected_encoding,
        "detected_delimiter": detected_delimiter,
        "original_rows": original_rows,
        "blank_rows_dropped": blank_rows_dropped,
        "malformed_rows_skipped": malformed_rows_skipped,
        "malformed_line_samples": malformed_line_samples,
        "duplicate_rows_detected": duplicate_rows_detected,
        "converted_columns": converted_cols,
        "warnings": warnings,
        "evaluations": evaluations,
    }

    return df, metadata
