"""Pinned public SPY option archive access, validation and extraction.

The raw archive is large (~271 MB compressed) and is never committed. The
committed artifacts in data/ are compact derived surfaces built from this
source. Public download uses timeouts, bounded retries, checksum validation
and atomic replacement.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import httpx
import numpy as np

from .core import TARGET_HORIZONS

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_ARCHIVE = DATA_DIR / "raw" / "spy-v1.zip"
SLUG = "kylegraupe/spy-daily-eod-options-quotes-2020-2022"
SOURCE_URL = f"https://www.kaggle.com/datasets/{SLUG}"
DOWNLOAD_URL = f"https://api.kaggle.com/v1/datasets/download/{SLUG}?datasetVersionNumber=1"
DIGEST = "33a7dc2dfe9dd7bd0f52f155e39511b4cf4ed2c1f91e23e9e8f54c1d486a1e5a"
MEMBER = "spy_2020_2022.csv"
MAX_BYTES = 290_000_000
ROW_COUNT = 3_589_079
DATE_COUNT = 758

EXPECTED_COLUMNS = [
    "QUOTE_UNIXTIME",
    "QUOTE_READTIME",
    "QUOTE_DATE",
    "QUOTE_TIME_HOURS",
    "UNDERLYING_LAST",
    "EXPIRE_DATE",
    "EXPIRE_UNIX",
    "DTE",
    "C_DELTA",
    "C_GAMMA",
    "C_VEGA",
    "C_THETA",
    "C_RHO",
    "C_IV",
    "C_VOLUME",
    "C_LAST",
    "C_SIZE",
    "C_BID",
    "C_ASK",
    "STRIKE",
    "P_BID",
    "P_ASK",
    "P_SIZE",
    "P_LAST",
    "P_DELTA",
    "P_GAMMA",
    "P_VEGA",
    "P_THETA",
    "P_RHO",
    "P_IV",
    "P_VOLUME",
    "STRIKE_DISTANCE",
    "STRIKE_DISTANCE_PCT",
]
QUOTE_DATE_INDEX = 2
UNDERLYING_INDEX = 4
EXPIRE_DATE_INDEX = 5
C_BID_INDEX = 17
C_ASK_INDEX = 18
STRIKE_INDEX = 19
P_BID_INDEX = 20
P_ASK_INDEX = 21


def sha256(path):
    """Return the SHA-256 hex digest of a file."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def valid(path, digest=DIGEST):
    """True when path exists and matches the expected SHA-256 digest."""
    path = Path(path)
    if not path.is_file():
        return False
    return sha256(path) == digest


def validate_header(header_line):
    """Validate the pinned 33-column Kaggle header and return parsed names."""
    if isinstance(header_line, bytes):
        header_line = header_line.decode("utf-8-sig")
    names = [part.strip().strip("[]").strip() for part in header_line.split(",")]
    if len(names) != len(EXPECTED_COLUMNS):
        raise ValueError(f"Unexpected column count: {len(names)}")
    if names != EXPECTED_COLUMNS:
        raise ValueError("Unexpected source schema: column names differ from pinned v1")
    return names


def _parse_float(token):
    text = token.strip()
    if not text:
        return float("nan")
    return float(text)


def _open_member(path):
    archive = ZipFile(path)
    if MEMBER not in archive.namelist():
        archive.close()
        raise ValueError(f"Archive is missing member {MEMBER}")
    return archive, archive.open(MEMBER)


def month_end_dates(path, *, expected_rows=ROW_COUNT, expected_dates=DATE_COUNT):
    """Stream the archive once to find unique quote dates and month-end dates."""
    archive, handle = _open_member(path)
    try:
        validate_header(handle.readline())
        seen = set()
        count = 0
        for raw in handle:
            count += 1
            parts = raw.split(b",", 3)
            if len(parts) < 3:
                raise ValueError(f"Malformed CSV row at {count}")
            seen.add(parts[QUOTE_DATE_INDEX].strip().decode())
        if expected_rows is not None and count != expected_rows:
            raise ValueError(f"Row count mismatch: {count} != {expected_rows}")
        if expected_dates is not None and len(seen) != expected_dates:
            raise ValueError(f"Date count mismatch: {len(seen)} != {expected_dates}")
        dates = sorted(seen)
        for item in dates:
            date.fromisoformat(item)
        by_month = {}
        for item in dates:
            by_month[item[:7]] = item
        month_ends = sorted(by_month.values())
        diagnostics = {
            "rows_scanned": int(count),
            "distinct_dates": int(len(dates)),
            "month_end_dates": month_ends,
        }
        return month_ends, diagnostics
    finally:
        handle.close()
        archive.close()


def extract_surfaces(path, wanted_dates, targets=TARGET_HORIZONS):
    """Second stream pass: extract quote rows for month-end dates and target tenors."""
    wanted = set(wanted_dates)
    rows_by_date = defaultdict(lambda: defaultdict(list))
    spot_by_date = {}
    archive, handle = _open_member(path)
    try:
        validate_header(handle.readline())
        matched = 0
        for count, raw in enumerate(handle, 1):
            parts = raw.split(b",", 22)
            if len(parts) < P_ASK_INDEX + 1:
                raise ValueError(f"Malformed CSV row at {count}")
            quote_date = parts[QUOTE_DATE_INDEX].strip().decode()
            if quote_date not in wanted:
                continue
            matched += 1
            spot = _parse_float(parts[UNDERLYING_INDEX])
            if not (0.0 < spot < 1e5):
                raise ValueError(f"Invalid spot {spot} on {quote_date}")
            prior = spot_by_date.setdefault(quote_date, spot)
            if prior != spot:
                raise ValueError(f"Inconsistent spot on {quote_date}: {prior} vs {spot}")
            expiry = parts[EXPIRE_DATE_INDEX].strip().decode()
            strike = _parse_float(parts[STRIKE_INDEX])
            call_bid = _parse_float(parts[C_BID_INDEX])
            call_ask = _parse_float(parts[C_ASK_INDEX])
            put_bid = _parse_float(parts[P_BID_INDEX])
            put_ask = _parse_float(parts[P_ASK_INDEX])
            rows_by_date[quote_date][expiry].append((strike, call_bid, call_ask, put_bid, put_ask))
    finally:
        handle.close()
        archive.close()
    surfaces = []
    for quote_date in sorted(rows_by_date):
        by_expiry = rows_by_date[quote_date]
        expiries = sorted(by_expiry)
        base = date.fromisoformat(quote_date)
        used = set()
        for target in targets:
            candidates = [item for item in expiries if item not in used]
            if not candidates:
                continue
            expiry = min(
                candidates,
                key=lambda item: (abs((date.fromisoformat(item) - base).days - int(target)), item),
            )
            dte = (date.fromisoformat(expiry) - base).days
            if dte <= 0:
                continue
            used.add(expiry)
            rows = np.asarray(sorted(by_expiry[expiry]), dtype=float)
            surfaces.append(
                {
                    "date": quote_date,
                    "target": int(target),
                    "expiry": expiry,
                    "dte": int(dte),
                    "spot": float(spot_by_date[quote_date]),
                    "rows": rows,
                }
            )
    surfaces.sort(key=lambda item: (item["date"], item["target"]))
    diagnostics = {
        "matched_rows": int(matched),
        "surfaces_extracted": int(len(surfaces)),
    }
    return surfaces, diagnostics


def scan_archive(path, *, targets=TARGET_HORIZONS):
    """Return extracted surfaces and EDA diagnostics for the pinned archive."""
    month_ends, first = month_end_dates(path)
    surfaces, second = extract_surfaces(path, month_ends, targets=targets)
    diagnostics = {**first, **second}
    return surfaces, diagnostics


def _default_stream(method, url):
    return httpx.stream(
        method,
        url,
        timeout=httpx.Timeout(45.0, connect=15.0),
        follow_redirects=True,
    )


def download(
    path=RAW_ARCHIVE,
    *,
    url=DOWNLOAD_URL,
    expected_digest=DIGEST,
    max_bytes=MAX_BYTES,
    attempts=3,
    refresh=False,
    stream_factory=None,
    sleep=time.sleep,
):
    """Download and atomically install the raw archive with bounded retries.

    A failed or invalid download never replaces an existing verified file.
    """
    path = Path(path)
    cached = valid(path, expected_digest)
    if cached and not refresh:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    factory = stream_factory or _default_stream
    last_error = None
    for attempt in range(int(attempts)):
        try:
            with factory("GET", url) as response:
                response.raise_for_status()
                with temp.open("wb") as handle:
                    written = 0
                    for chunk in response.iter_bytes(1024**2):
                        written += len(chunk)
                        if written > int(max_bytes):
                            raise ValueError("Oversize archive")
                        handle.write(chunk)
            if not valid(temp, expected_digest):
                raise ValueError("Unexpected SPY archive checksum")
            temp.replace(path)
            return path
        except (httpx.HTTPError, OSError, ValueError) as error:
            last_error = error
            if attempt == int(attempts) - 1:
                break
            sleep(2**attempt)
        finally:
            temp.unlink(missing_ok=True)
    if cached:
        return path
    raise RuntimeError(
        f"Could not verify or download {path}. Download Kaggle v1 manually from {SOURCE_URL}."
    ) from last_error


def locate_raw(explicit=None, *, offline=False, allow_sibling=True):
    """Find a verified raw archive, downloading into data/raw when needed."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env_path = os.environ.get("STRIKE_DENSITY_RAW")
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(RAW_ARCHIVE)
    if allow_sibling:
        candidates.append(
            Path(__file__).resolve().parents[2] / "volatility-field" / "data" / "raw" / "spy-v1.zip"
        )
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve() if candidate.exists() else candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        if valid(candidate):
            return candidate
        if explicit and candidate == Path(explicit) and candidate.exists():
            raise ValueError(f"Explicit raw archive failed checksum validation: {candidate}")
    if offline:
        raise FileNotFoundError(
            f"No verified raw archive found. Place {MEMBER} archive at {RAW_ARCHIVE} "
            f"from {SOURCE_URL} or run without --offline."
        )
    return download(RAW_ARCHIVE)
