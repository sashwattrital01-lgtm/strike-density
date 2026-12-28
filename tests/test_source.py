"""Tests for raw archive validation, extraction and resilient download logic."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import httpx
import numpy as np
import pytest

from engine import source


def _csv_row(quote_date, spot, expiry, dte, strike, c_bid, c_ask, p_bid, p_ask):
    fields = [""] * len(source.EXPECTED_COLUMNS)
    fields[source.QUOTE_DATE_INDEX] = quote_date
    fields[source.UNDERLYING_INDEX] = f"{spot:.2f}"
    fields[source.EXPIRE_DATE_INDEX] = expiry
    fields[7] = str(dte)
    fields[source.C_BID_INDEX] = f"{c_bid:.2f}"
    fields[source.C_ASK_INDEX] = f"{c_ask:.2f}"
    fields[source.STRIKE_INDEX] = f"{strike:.2f}"
    fields[source.P_BID_INDEX] = f"{p_bid:.2f}"
    fields[source.P_ASK_INDEX] = f"{p_ask:.2f}"
    return ",".join(fields)


def _write_archive(path: Path, lines: list[str]) -> str:
    header = ",".join(f"[{name}]" for name in source.EXPECTED_COLUMNS)
    payload = (header + "\n" + "\n".join(lines) + "\n").encode("utf-8")
    with ZipFile(path, "w") as handle:
        handle.writestr(source.MEMBER, payload)
    return source.sha256(path)


def test_validate_header_accepts_pinned_schema_and_rejects_drift():
    header = ",".join(f" [{name}] " for name in source.EXPECTED_COLUMNS)
    assert source.validate_header(header.encode("utf-8-sig")) == source.EXPECTED_COLUMNS

    with pytest.raises(ValueError, match="column count"):
        source.validate_header("a,b,c")

    wrong = list(source.EXPECTED_COLUMNS)
    wrong[-1] = "OTHER"
    with pytest.raises(ValueError, match="column names differ"):
        source.validate_header(",".join(wrong))


def test_month_end_dates_and_extract_surfaces_on_synthetic_archive(tmp_path):
    archive = tmp_path / "mini.zip"
    rows = [
        _csv_row("2022-06-29", 380.0, "2022-07-29", 30, 380.0, 10.0, 10.5, 9.5, 10.0),
        _csv_row("2022-06-30", 377.0, "2022-07-08", 8, 377.0, 5.0, 5.2, 4.8, 5.0),
        _csv_row("2022-06-30", 377.0, "2022-07-29", 29, 375.0, 12.0, 12.4, 9.8, 10.1),
        _csv_row("2022-06-30", 377.0, "2022-07-29", 29, 380.0, 9.0, 9.3, 11.7, 12.1),
        _csv_row("2022-07-29", 412.0, "2022-08-05", 7, 412.0, 4.5, 4.7, 4.3, 4.5),
    ]
    _write_archive(archive, rows)

    month_ends, first = source.month_end_dates(archive, expected_rows=5, expected_dates=3)
    assert month_ends == ["2022-06-30", "2022-07-29"]
    assert first["rows_scanned"] == 5
    assert first["distinct_dates"] == 3

    surfaces, second = source.extract_surfaces(archive, month_ends, targets=(7, 30))
    assert second == {"matched_rows": 4, "surfaces_extracted": 3}
    assert [(s["date"], s["target"], s["expiry"], s["dte"]) for s in surfaces] == [
        ("2022-06-30", 7, "2022-07-08", 8),
        ("2022-06-30", 30, "2022-07-29", 29),
        ("2022-07-29", 7, "2022-08-05", 7),
    ]
    np.testing.assert_array_equal(surfaces[1]["rows"][:, 0], np.array([375.0, 380.0]))


def test_download_retries_validates_checksum_and_preserves_existing_file(tmp_path):
    target = tmp_path / "spy-v1.zip"
    payload = b"verified-archive-bytes"
    digest = hashlib.sha256(payload).hexdigest()
    sleeps = []
    calls = 0

    class _Response:
        def __init__(self, body, status_error=None):
            self._body = body
            self._status_error = status_error

        def raise_for_status(self):
            if self._status_error is not None:
                raise self._status_error

        def iter_bytes(self, _chunk_size):
            yield self._body

    @contextmanager
    def flaky_factory(_method, _url):
        nonlocal calls
        calls += 1
        if calls == 1:
            yield _Response(b"", httpx.ConnectError("transient"))
        else:
            yield _Response(payload)

    saved = source.download(
        target,
        expected_digest=digest,
        max_bytes=1024,
        attempts=3,
        stream_factory=flaky_factory,
        sleep=sleeps.append,
    )
    assert saved == target
    assert target.read_bytes() == payload
    assert calls == 2
    assert sleeps == [1]

    # Oversize or bad-checksum refresh must fail cleanly without replacing the verified file.
    @contextmanager
    def bad_digest_factory(_method, _url):
        yield _Response(b"corrupt")

    kept = source.download(
        target,
        expected_digest=digest,
        max_bytes=1024,
        attempts=2,
        refresh=True,
        stream_factory=bad_digest_factory,
        sleep=lambda _s: None,
    )
    assert kept == target
    assert target.read_bytes() == payload
    assert not target.with_suffix(".zip.part").exists()

    fresh = tmp_path / "fresh.zip"
    with pytest.raises(RuntimeError, match="Could not verify or download"):
        source.download(
            fresh,
            expected_digest=digest,
            max_bytes=4,
            attempts=2,
            stream_factory=flaky_factory,
            sleep=lambda _s: None,
        )
    assert not fresh.exists()


def test_locate_raw_rejects_corrupt_explicit_path(tmp_path):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not-the-pinned-archive")
    with pytest.raises(ValueError, match="failed checksum validation"):
        source.locate_raw(explicit=bad, offline=True, allow_sibling=False)
    with pytest.raises(FileNotFoundError, match="No verified raw archive found"):
        source.locate_raw(explicit=tmp_path / "missing.zip", offline=True, allow_sibling=False)
